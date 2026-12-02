"""The submission server through FastAPI's test client: the API as the web UI uses it, and the UI's files.
No worker runs: the tests finish submissions themselves."""
import re
import sys
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from viobench.tools.runner.run import fuel_statistics  # noqa: E402
from viobench.tools.server import app as server  # noqa: E402
from viobench.tools.server import teams  # noqa: E402
from viobench.tools.server.store import Store  # noqa: E402
from tests.test_evaluation_jobs import start_job  # noqa: E402

MODULE = b"\0asm\x01\0\0\0" + bytes([1, 4, 1, 0x60, 0, 0])  # one empty function type: a module, not a Python bundle
NAN = float("nan")


@pytest.fixture
def api(tmp_path, monkeypatch):
    store = Store(tmp_path)
    store.set_evaluations(["a" * 40])
    monkeypatch.setattr(server, "_store", store)
    client = TestClient(server.app)
    client.headers["Authorization"] = f"Bearer {store.add_team('team')}"
    return client, store


def results(rpe):
    return {"hash": "a" * 40, "completed": True, "frames": 1, **fuel_statistics(np.array([4.1e6])),
            "duration_s": 1, "fuel_init": 0, "wall_init_s": 0, "wall_per_frame_median_ms": 1, "wall_per_frame_p95_ms": 1,
            "metrics": {"sim3_ate_rmse": 0.2, "rpe_translation_rmse": rpe, "rpe_rotation_rmse": 0, "ate_rmse": 0, "rotation_rmse": 0,
                        "velocity_rmse": 0, "angular_velocity_rmse": 0, "drift_per_metre": float("inf")}}


def finish_submission(store, submission_id, results=None, error=None):
    with store._connect() as connection:
        [job] = connection.execute("SELECT * FROM evaluation_jobs WHERE submission_id = ?", (submission_id,)).fetchall()
    if results is not None:
        directory = store.report_dir(submission_id, job["episode_hash"]) / "logs" / job["episode_hash"]
        directory.mkdir(parents=True)
        np.save(directory / "fuel.npy", np.array([4.1e6]))
    start_job(store, job["id"])
    store.finish_job(job["id"], result=results, error=error)


@pytest.mark.parametrize("path, media_type", [("/", "text/html"), ("/app.js", "text/javascript"), ("/style.css", "text/css")])
def test_ui_files_are_public_and_confined(path, media_type):
    response = TestClient(server.app).get(path)
    assert response.status_code == 200 and response.headers["content-type"].startswith(media_type)
    policy = response.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "script-src 'self'" in policy and "frame-ancestors 'none'" in policy
    assert response.headers["x-content-type-options"] == "nosniff"


def test_ui_never_parses_server_text_as_html():
    script = server.UI_FILES["app.js"].decode()
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function", script)
    for match in re.finditer(r'(?:src|href)="([^"]+)"', server.UI_FILES["index.html"].decode()):  # same origin, relative
        assert match.group(1) in ("style.css", "app.js", "data:,")


def test_non_finite_metrics_come_back_as_null(api):
    client, store = api
    created = client.post("/submissions", files={"file": ("x.wasm", MODULE)}, data={"label": "v1"})
    assert created.status_code == 201
    finish_submission(store, created.json()["id"], results=results(NAN))
    [listed] = client.get("/submissions").json()
    assert listed["status"] == "done" and "results" not in listed
    assert listed["summary"]["rpe_translation_rmse_median"] is None and listed["summary"]["fuel_per_frame_max"] == 4.1e6
    assert "fuel_per_frame_median" not in listed["summary"]  # pooled percentiles need the samples: details only
    detail = client.get(f"/submissions/{listed['id']}")
    assert detail.status_code == 200 and detail.json()["results"]["summary"]["fuel_per_frame_median"] == 4.1e6
    assert detail.json()["results"]["episodes"][0]["metrics"]["rpe_translation_rmse"] is None
    assert detail.json()["results"]["episodes"][0]["metrics"]["drift_per_metre"] is None


def test_errors_carry_a_detail_the_ui_shows(api):
    client, store = api
    assert client.get("/submissions", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/submissions", files={"file": ("x.wasm", b"not wasm")}).json()["detail"].startswith("not a WebAssembly module")
    first = client.post("/submissions", files={"file": ("x.wasm", MODULE)}).json()
    refused = client.post("/submissions", files={"file": ("x.wasm", MODULE)})
    assert refused.status_code == 429 and "today's quota" in refused.json()["detail"]
    finish_submission(store, first["id"], error="no episode completed")
    [listed] = client.get("/submissions").json()
    assert listed["status"] == "failed" and listed["summary"] is None
    assert client.post("/submissions", files={"file": ("x.wasm", MODULE)}).status_code == 429  # Failed evaluations still count.


def test_unlimited_team_has_no_daily_quota(api):
    client, store = api
    unlimited = {"Authorization": f"Bearer {store.add_team('debug', unlimited=True)}"}
    for headers in ({}, unlimited):
        for _ in range(store.config.uploads.daily_quota):
            assert client.post("/submissions", files={"file": ("x.wasm", MODULE)}, headers=headers).status_code == 201
    assert client.post("/submissions", files={"file": ("x.wasm", MODULE)}).status_code == 429
    assert client.post("/submissions", files={"file": ("x.wasm", MODULE)}, headers=unlimited).status_code == 201
    assert [unlimited for _, _, unlimited, _ in store.teams()] == [False, True]


@pytest.mark.parametrize("running", [False, True])
def test_daily_quota_allows_another_upload_while_jobs_are_pending(api, running):
    client, store = api
    store.set_config(replace(store.config, uploads=replace(store.config.uploads, daily_quota=2)))
    first = client.post("/submissions", files={"file": ("first.wasm", MODULE)})
    assert first.status_code == 201
    if running:
        assert store.claim_next()["submission_id"] == first.json()["id"]
    second = client.post("/submissions", files={"file": ("second.wasm", MODULE)})
    assert second.status_code == 201
    assert client.post("/submissions", files={"file": ("third.wasm", MODULE)}).status_code == 429
    detail = client.get(f"/submissions/{first.json()['id']}").json()
    assert detail["status"] == ("running" if running else "queued")
    assert not {"initial_status", "started", "finished"} & detail.keys()
    assert "initial" not in detail["jobs"][0]
    assert "daily_failed_quota" not in client.get("/config").json()


def test_admin_can_read_all_submissions_without_exposing_tokens(api):
    client, store = api
    team_token = client.headers["Authorization"].removeprefix("Bearer ")
    # Neither the account name nor an unlimited quota grants admin access.
    other_token = store.add_team("admin", unlimited=True, team_type="participant")
    other = {"Authorization": f"Bearer {other_token}"}
    admin_token = store.add_team("instructors", team_type="admin")
    admin = {"Authorization": f"Bearer {admin_token}"}
    for headers, name, kind in [({}, "team", "test"), (other, "admin", "participant"), (admin, "instructors", "admin")]:
        config = client.get("/config", headers=headers).json()
        assert config["team_name"] == name and config["team_type"] == kind  # Even before any submissions exist.
        assert "is_admin" not in config and "is_participant" not in config
    first = client.post("/submissions", files={"file": ("one.wasm", MODULE)}).json()["id"]
    finish_submission(store, first, results=results(0.1))
    second = client.post("/submissions", files={"file": ("two.wasm", MODULE)}, headers=other).json()["id"]

    for headers, own, foreign, name, kind in [({}, first, second, "team", "test"), (other, second, first, "admin", "participant")]:
        [row] = client.get("/submissions", headers=headers).json()
        assert row["id"] == own and row["team_name"] == name and row["team_type"] == kind
        detail = client.get(f"/submissions/{own}", headers=headers)
        assert detail.status_code == 200
        assert detail.json()["team_name"] == name and detail.json()["team_type"] == kind
        assert client.get(f"/submissions/{foreign}", headers=headers).status_code == 404

    listed = client.get("/submissions", headers=admin)
    assert [(row["id"], row["team_name"]) for row in listed.json()] == [(second, "admin"), (first, "team")]
    assert listed.json()[0]["team_type"] == "participant" and listed.json()[1]["team_type"] == "test"
    assert listed.json()[1]["summary"]["rpe_translation_rmse_median"] == 0.1
    details = [client.get(f"/submissions/{submission_id}", headers=admin) for submission_id in (first, second)]
    assert all(response.status_code == 200 for response in details)
    assert [response.json()["team_name"] for response in details] == ["team", "admin"]
    assert details[0].json()["team_type"] == "test" and details[1].json()["team_type"] == "participant"
    assert details[0].json()["results"]["summary"]["rpe_translation_rmse_median"] == 0.1
    assert client.get("/submissions/missing", headers=admin).status_code == 404
    for response in [listed, *details, client.get("/config", headers=admin)]:
        for secret in (team_token, other_token, admin_token):
            assert secret not in response.text
    assert store.is_admin("unknown") is False
    assert store.team_type("unknown") is None
    assert store.submissions("unknown") == []
    assert store.get("unknown", first) is None


def test_admin_marks_individual_baselines_without_changing_ownership_or_privacy(api):
    client, store = api
    owner = store.add_team("reference", team_type="participant", unlimited=True)
    own = {"Authorization": f"Bearer {owner}"}
    admin = {"Authorization": f"Bearer {store.add_team('instructors', team_type='admin')}"}
    submission_id = client.post("/submissions", headers=own, files={"file": ("reference.wasm", MODULE)}).json()["id"]
    finish_submission(store, submission_id, results=results(0.1))
    before = store.configuration(owner)
    original = store.get(owner, submission_id)
    assert original["baseline"] is False
    assert client.get("/comparison").json()["points"] == []
    path = f"/submissions/{submission_id}/baseline"
    marked = client.put(path, headers=admin, json={"baseline": True})
    assert marked.status_code == 200 and marked.json()["baseline"] is True
    assert store.get(owner, submission_id) == original | {"baseline": True}
    assert store.configuration(owner) == before
    assert store.team_type(owner) == "participant"
    assert [point["id"] for point in client.get("/comparison").json()["points"]] == [submission_id]
    assert client.get(f"/submissions/{submission_id}").status_code == 404
    assert client.get("/submissions").json() == []
    assert client.get(f"/submissions/{submission_id}", headers=own).status_code == 200
    next_upload = client.post("/submissions", headers=own, files={"file": ("new.wasm", MODULE)})
    assert next_upload.status_code == 201 and next_upload.json()["baseline"] is False
    assert client.put(path, headers=admin, json={"baseline": False}).status_code == 200
    assert client.get("/comparison").json()["points"] == []
    assert store.get(owner, submission_id)["results"] == original["results"]
    assert store.upload_path(submission_id).read_bytes() == MODULE


@pytest.mark.parametrize("authorization,status", [(None, 401), ("Bearer wrong", 401), ("owner", 403)])
def test_baseline_selection_requires_admin(api, authorization, status):
    client, store = api
    owner = client.headers["Authorization"]
    submission_id = client.post("/submissions", files={"file": ("solution.wasm", MODULE)}).json()["id"]
    client.headers.pop("Authorization")
    headers = {"Authorization": owner if authorization == "owner" else authorization} if authorization else {}
    response = client.put(f"/submissions/{submission_id}/baseline", headers=headers, json={"baseline": True})
    assert response.status_code == status
    assert store.get(owner.removeprefix("Bearer "), submission_id)["baseline"] is False


@pytest.mark.parametrize("body", [{}, {"baseline": "true"}, {"baseline": 1}, {"baseline": None},
                                  {"baseline": True, "unexpected": True}])
def test_baseline_selection_requires_a_strict_boolean_and_rejects_unknown_fields(api, body):
    client, store = api
    admin = {"Authorization": f"Bearer {store.add_team('instructors', team_type='admin')}"}
    submission_id = client.post("/submissions", files={"file": ("solution.wasm", MODULE)}).json()["id"]
    assert client.put(f"/submissions/{submission_id}/baseline", headers=admin, json=body).status_code == 422
    assert client.get(f"/submissions/{submission_id}").json()["baseline"] is False
    assert client.put("/submissions/missing/baseline", headers=admin, json={"baseline": True}).status_code == 404


def test_only_admins_download_uploads(api):
    client, store = api
    submission_id = client.post("/submissions", files={"file": ("solution.wasm", MODULE)}).json()["id"]
    assert client.get(f"/submissions/{submission_id}/file").status_code == 403  # not even the owner
    admin = {"Authorization": f"Bearer {store.add_team('instructors', team_type='admin')}"}
    response = client.get(f"/submissions/{submission_id}/file", headers=admin)
    assert response.status_code == 200 and response.content == MODULE
    assert response.headers["content-type"] == "application/wasm"
    assert response.headers["content-disposition"] == f'attachment; filename="{submission_id}.wasm"'
    assert client.get("/submissions/missing/file", headers=admin).status_code == 404
    assert client.delete(f"/submissions/{submission_id}", headers=admin).status_code == 200
    assert client.get(f"/submissions/{submission_id}/file", headers=admin).status_code == 404


def test_baseline_is_no_longer_an_account_type(api):
    _, store = api
    token = store.add_team("ordinary", team_type="participant")
    with pytest.raises(ValueError):
        store.add_team("obsolete", team_type="baseline")
    with pytest.raises(ValueError):
        store.update_team(token, team_type="baseline")
    assert store.team_type(token) == "participant"


@pytest.mark.parametrize("unlimited", [False, True])
def test_admin_cannot_upload(api, unlimited):
    client, store = api
    headers = {"Authorization": f"Bearer {store.add_team('admin', unlimited=unlimited, team_type="admin")}"}
    response = client.post("/submissions", files={"file": ("x.wasm", MODULE)}, headers=headers)
    assert response.status_code == 403
    assert client.get("/submissions", headers=headers).json() == []
    assert list(store.uploads.iterdir()) == []


@pytest.mark.parametrize("authorization", [None, "Bearer wrong"])
@pytest.mark.parametrize("method,path", [("GET", "/config"), ("GET", "/comparison"), ("GET", "/submissions"),
                                         ("GET", "/submissions/missing"), ("GET", "/submissions/missing/file"),
                                         ("POST", "/submissions"),
                                         ("PUT", "/submission-pause"), ("GET", "/evaluations"),
                                         ("PUT", "/evaluations"), ("POST", "/evaluations/schedule"),
                                         ("POST", "/evaluations/jobs/1/rerun"), ("POST", "/evaluations/rerun-failed")])
def test_api_requires_a_valid_token(api, authorization, method, path):
    client, _ = api
    client.headers.pop("Authorization")
    headers = {"Authorization": authorization} if authorization else {}
    kwargs = {"files": {"file": ("x.wasm", MODULE)}} if method == "POST" else {}
    if path == "/evaluations/schedule":
        kwargs = {"json": {}}
    elif method == "PUT":
        kwargs = {"json": {"hashes": ["a" * 40]} if path == "/evaluations" else {"message": "Maintenance"}}
    response = client.request(method, path, headers=headers, **kwargs)
    assert response.status_code == 401 and response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("flags,kind,unlimited", [
    ([], "test", False),
    (["--type", "admin"], "admin", False),
    (["--type", "participant"], "participant", False),
    (["--type", "participant", "--unlimited"], "participant", True),
])
def test_cli_creates_and_lists_account_types(api, monkeypatch, capsys, flags, kind, unlimited):
    _, store = api
    monkeypatch.setattr(teams, "Store", lambda: store)
    monkeypatch.setattr(sys, "argv", ["teams", "add", *flags, "account"])
    teams.main()
    token, name = capsys.readouterr().out.split()
    assert name == "account" and store.is_admin(token) is (kind == "admin")
    assert store.team_type(token) == kind
    assert store.teams()[-1] == (token, "account", unlimited, kind)
    monkeypatch.setattr(sys, "argv", ["teams", "list"])
    teams.main()
    [listed] = [line for line in capsys.readouterr().out.splitlines() if line.startswith(token)]
    assert f"({kind})" in listed
    assert ("(unlimited)" in listed) is unlimited


def test_explicit_tokens_are_repeatable_across_fresh_stores_and_defaults_stay_random(tmp_path):
    stores = [Store(tmp_path / name) for name in ("first", "second")]
    for store in stores:
        assert store.add_team("fixed", token="fixed_TOKEN-09") == "fixed_TOKEN-09"
        assert store.is_team("fixed_TOKEN-09")
    random_tokens = [stores[0].add_team("random") for _ in range(2)]
    assert len(set(random_tokens)) == 2
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{32}", token) for token in random_tokens)


@pytest.mark.parametrize("token", ["", "has space", "naïve", "slash/value", "line\nbreak"])
def test_invalid_explicit_tokens_create_no_accounts(api, token):
    _, store = api
    before = store.teams()
    with pytest.raises(ValueError):
        store.add_team("invalid", token=token)
    assert store.teams() == before


def test_fixed_tokens_authenticate_with_their_configured_roles_and_allowances(api):
    client, store = api
    for name, kind, unlimited in (("participant", "participant", False), ("reference", "participant", True),
                                  ("admin", "admin", False)):
        token = f"test-{name}"
        assert store.add_team(name, team_type=kind, unlimited=unlimited, token=token) == token
        headers = {"Authorization": f"Bearer {token}"}
        config = client.get("/config", headers=headers)
        assert config.status_code == 200 and config.json()["team_type"] == kind
        assert config.json()["allowance"]["unlimited"] is unlimited
        upload = client.post("/submissions", headers=headers, files={"file": ("solution.wasm", MODULE)})
        assert upload.status_code == (403 if kind == "admin" else 201)
    assert client.post("/submissions", headers={"Authorization": "Bearer test-reference"},
                       files={"file": ("again.wasm", MODULE)}).status_code == 201
    assert client.post("/submissions", headers={"Authorization": "Bearer test-participant"},
                       files={"file": ("again.wasm", MODULE)}).status_code == 429


def test_cli_explicit_token_is_printed_and_collision_never_updates_account(api, monkeypatch, capsys):
    _, store = api
    monkeypatch.setattr(teams, "Store", lambda: store)
    monkeypatch.setattr(sys, "argv", ["teams", "add", "--type", "participant", "--unlimited", "--token", "fixed-token", "reference"])
    teams.main()
    assert capsys.readouterr().out.split() == ["fixed-token", "reference"]
    before = store.teams()
    assert before[-1] == ("fixed-token", "reference", True, "participant")
    with pytest.raises(ValueError, match="token already"):
        store.add_team("replacement", team_type="admin", token="fixed-token")
    assert store.teams() == before
    monkeypatch.setattr(sys, "argv", ["teams", "add", "--type", "admin", "--token", "fixed-token", "replacement"])
    with pytest.raises(SystemExit) as error:
        teams.main()
    output = capsys.readouterr()
    assert error.value.code == 2 and "token already" in output.err
    assert "Traceback" not in output.err and output.out == "" and store.teams() == before


@pytest.mark.parametrize("arguments", [["--token", "new-token", "first", "second"], ["--token", "bad token", "first"]])
def test_cli_invalid_explicit_token_request_creates_no_accounts(api, monkeypatch, capsys, arguments):
    _, store = api
    before = store.teams()
    monkeypatch.setattr(teams, "Store", lambda: store)
    monkeypatch.setattr(sys, "argv", ["teams", "add", *arguments])
    with pytest.raises(SystemExit) as error:
        teams.main()
    output = capsys.readouterr()
    assert error.value.code == 2 and "token" in output.err and "Traceback" not in output.err
    assert output.out == "" and store.teams() == before


def test_invalid_account_type_is_rejected(api, monkeypatch, capsys):
    _, store = api
    before = store.teams()
    with pytest.raises(ValueError):
        store.add_team("invalid", team_type="unknown")
    monkeypatch.setattr(teams, "Store", lambda: store)
    monkeypatch.setattr(sys, "argv", ["teams", "add", "--type", "unknown", "invalid"])
    with pytest.raises(SystemExit) as error:
        teams.main()
    assert error.value.code == 2
    assert "--type" in capsys.readouterr().err
    assert store.teams() == before


def test_cli_updates_roles_and_access_without_changing_the_account(api, monkeypatch):
    client, store = api
    # Duplicate names are allowed; updates must select only the exact token.
    token = store.add_team("team", unlimited=True)
    headers = {"Authorization": f"Bearer {token}"}
    foreign = client.post("/submissions", files={"file": ("other.wasm", MODULE)}).json()["id"]
    own = client.post("/submissions", files={"file": ("own.wasm", MODULE)}, headers=headers).json()["id"]
    finish_submission(store, own, results=results(0.1))
    original = client.get(f"/submissions/{own}", headers=headers).json()
    unchanged_team = store.teams()[0]
    monkeypatch.setattr(teams, "Store", lambda: store)

    for kind in ["participant", "admin", "test"]:
        admin = kind == "admin"
        monkeypatch.setattr(sys, "argv", ["teams", "update", "--type", kind, "--", token])
        teams.main()
        assert store.teams() == [unchanged_team, (token, "team", True, kind)]
        assert client.get("/config", headers=headers).json()["team_type"] == kind
        assert client.get(f"/submissions/{own}", headers=headers).json() == {**original, "team_type": kind}
        visible = {row["id"] for row in client.get("/submissions", headers=headers).json()}
        assert visible == ({own, foreign} if admin else {own})
        assert client.get(f"/submissions/{foreign}", headers=headers).status_code == (200 if admin else 404)
        if admin:
            assert client.post("/submissions", files={"file": ("x.wasm", MODULE)}, headers=headers).status_code == 403
    # Revocation restores uploads immediately, using the same token and existing client.
    assert client.post("/submissions", files={"file": ("x.wasm", MODULE)}, headers=headers).status_code == 201


def test_invalid_role_updates_leave_accounts_unchanged(api, monkeypatch, capsys):
    _, store = api
    token = store.add_team("participant", team_type="participant")
    before = store.teams()
    monkeypatch.setattr(teams, "Store", lambda: store)
    for selected, kind in [
        ("unknown-token", "admin"),
        (token, "unknown"),
    ]:
        with pytest.raises(ValueError) as error:
            store.update_team(selected, team_type=kind)
        assert selected not in str(error.value)
        monkeypatch.setattr(sys, "argv", ["teams", "update", "--type", kind, "--", selected])
        with pytest.raises(SystemExit) as error:
            teams.main()
        assert error.value.code == 2
        assert selected not in capsys.readouterr().err
        assert store.teams() == before
    monkeypatch.setattr(sys, "argv", ["teams", "update", "--", token])
    with pytest.raises(SystemExit) as error:
        teams.main()
    assert error.value.code == 2 and "--type" in capsys.readouterr().err
    assert store.teams() == before


def test_cli_rotation_revokes_the_token_and_keeps_the_account(api, monkeypatch, capsys):
    client, store = api
    leaked = store.add_team("leaked", team_type="participant", unlimited=True, token="-leaked")  # needs `--`
    old = {"Authorization": f"Bearer {leaked}"}
    own = client.post("/submissions", files={"file": ("own.wasm", MODULE)}, headers=old).json()["id"]
    finish_submission(store, own, results=results(0.1))
    original = client.get(f"/submissions/{own}", headers=old).json()
    allowance = client.get("/config", headers=old).json()["allowance"]
    other = store.teams()[0]
    monkeypatch.setattr(teams, "Store", lambda: store)
    monkeypatch.setattr(sys, "argv", ["teams", "rotate", "--", leaked])
    teams.main()
    token, name = capsys.readouterr().out.split()
    assert name == "leaked" and token != leaked
    assert store.teams() == [other, (token, "leaked", True, "participant")]
    assert client.get("/submissions", headers=old).status_code == 401
    new = {"Authorization": f"Bearer {token}"}
    assert client.get(f"/submissions/{own}", headers=new).json() == original
    assert [row["id"] for row in client.get("/submissions", headers=new).json()] == [own]
    assert client.get("/config", headers=new).json()["allowance"] == allowance
    with store._connect() as connection:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []

    before = store.teams()
    monkeypatch.setattr(sys, "argv", ["teams", "rotate", "--", leaked])
    with pytest.raises(SystemExit) as error:
        teams.main()
    assert error.value.code == 2 and leaked not in capsys.readouterr().err
    assert store.teams() == before


def test_pause_control_requires_admin_and_a_valid_message(api):
    client, store = api
    admin = {"Authorization": f"Bearer {store.add_team('admin', team_type="admin")}"}
    assert client.get("/config").json()["pause_message"] is None
    assert client.put("/submission-pause", json={"message": "Maintenance"}).status_code == 403
    assert store.pause_message() is None
    assert client.put("/submission-pause", json={"message": "Maintenance"}, headers=admin).status_code == 200
    assert client.put("/submission-pause", json={"message": None}).status_code == 403
    for body, status in [({"message": "   \n"}, 400), ({"message": "x" * 1001}, 422),
                         ({"message": 7}, 422), ({}, 422)]:
        assert client.put("/submission-pause", json=body, headers=admin).status_code == status
        assert store.pause_message() == "Maintenance"
    assert client.post("/submissions", files={"file": ("x.wasm", MODULE)}, headers=admin).status_code == 403


def test_pause_persists_and_blocks_uploads_until_resumed(api, monkeypatch):
    client, store = api
    admin = {"Authorization": f"Bearer {store.add_team('admin', team_type="admin")}"}
    unlimited = {"Authorization": f"Bearer {store.add_team('debug', unlimited=True)}"}
    queued_token = store.add_team("already queued")
    queued_headers = {"Authorization": f"Bearer {queued_token}"}
    queued = store.add(queued_token, "queued", "queued.wasm", MODULE)

    async def unexpected_read(*args, **kwargs):
        pytest.fail("a paused upload must be rejected before reading the uploaded file")

    for message in ("Maintenance", "Maintenance: please try again tomorrow"):
        response = client.put("/submission-pause", json={"message": f"  {message}  "}, headers=admin)
        assert response.status_code == 200 and response.json() == {"pause_message": message}
        assert Store(store.directory).pause_message() == message
        for headers in ({}, unlimited, admin):
            assert client.get("/config", headers=headers).json()["pause_message"] == message
        with monkeypatch.context() as patch:
            patch.setattr("starlette.datastructures.UploadFile.read", unexpected_read)
            for headers in ({}, unlimited):
                rejected = client.post("/submissions", files={"file": ("x.wasm", b"not wasm")}, headers=headers)
                assert rejected.status_code == 503 and rejected.json()["detail"] == message
        assert [row["id"] for row in client.get("/submissions", headers=admin).json()] == [queued]
        assert client.get(f"/submissions/{queued}", headers=queued_headers).status_code == 200
        assert list(store.uploads.iterdir()) == [store.upload_path(queued)]

    assert store.claim_next()["submission_id"] == queued  # Pausing uploads does not stop work already queued.
    resumed = client.put("/submission-pause", json={"message": None}, headers=admin)
    assert resumed.status_code == 200 and resumed.json() == {"pause_message": None}
    assert Store(store.directory).pause_message() is None
    assert client.get("/config").json()["pause_message"] is None
    for headers in ({}, unlimited):
        assert client.post("/submissions", files={"file": ("x.wasm", MODULE)}, headers=headers).status_code == 201


def test_pause_after_upload_precheck_still_prevents_enqueue(api, monkeypatch):
    client, store = api
    add = store.add

    def pause_then_add(*args, **kwargs):
        store.set_pause_message("Maintenance began during upload")
        return add(*args, **kwargs)

    monkeypatch.setattr(store, "add", pause_then_add)
    response = client.post("/submissions", files={"file": ("x.wasm", MODULE)})
    assert response.status_code == 503 and response.json()["detail"] == "Maintenance began during upload"
    assert client.get("/submissions").json() == []
    assert list(store.uploads.iterdir()) == []


def test_evaluation_controls_require_admin(api):
    client, store = api
    before = store.evaluations()
    for method, path, body in [("GET", "/evaluations", None), ("PUT", "/evaluations", {"hashes": ["b" * 40]}),
                               ("POST", "/evaluations/schedule", {})]:
        assert client.request(method, path, json=body).status_code == 403
    assert store.evaluations() == before


def test_admin_selects_custom_hashes_and_schedules_missing_jobs(api):
    client, store = api
    admin = {"Authorization": f"Bearer {store.add_team('instructors', team_type="admin")}"}
    submission = client.post("/submissions", files={"file": ("x.wasm", MODULE)}).json()["id"]
    catalog = client.get("/evaluations", headers=admin).json()
    assert set(catalog) == {"hashes", "presets", "outdated_jobs", "outdated_running", "queued_jobs", "running_jobs"}
    assert catalog["presets"][0]["name"] == "public" and catalog["presets"][0]["hashes"]
    selected = client.put("/evaluations", json={"hashes": ["B" * 40]}, headers=admin)
    assert selected.status_code == 200 and selected.json()["hashes"] == ["b" * 40]
    assert set(selected.json()) == {"hashes", "presets", "scheduled", "outdated_jobs", "outdated_running", "queued_jobs", "running_jobs"}
    assert selected.json()["scheduled"] == 0
    assert client.get("/config").json()["evaluation_hashes"] == ["b" * 40]
    detail = client.get(f"/submissions/{submission}").json()
    assert detail["status"] == "incomplete"
    assert detail["progress"]["missing"] == 1 and detail["jobs"][0]["selected"] is False
    for expected in (1, 0):
        response = client.post("/evaluations/schedule", json={"submission_id": submission, "hashes": ["c" * 40]}, headers=admin)
        assert response.status_code == 200 and response.json()["scheduled"] == expected
    assert store.evaluation_hashes() == ["b" * 40]  # Ad hoc evaluation does not change the current set.
    for expected in (1, 0):
        response = client.put("/evaluations", json={"hashes": ["b" * 40], "backfill": True}, headers=admin)
        assert response.json()["scheduled"] == expected
    detail = client.get(f"/submissions/{submission}").json()
    assert detail["progress"]["queued"] == 1
    assert [job["episode_hash"] for job in detail["jobs"]] == ["a" * 40, "c" * 40, "b" * 40]
    assert client.post("/evaluations/schedule", json={}, headers=admin).json() == {"scheduled": 0}
    assert client.post("/evaluations/schedule", json={"submission_id": "missing"}, headers=admin).status_code == 404


@pytest.mark.parametrize("body,status", [({"hashes": []}, 400), ({"hashes": ["x" * 40]}, 400),
    ({"hashes": ["a" * 40, "A" * 40]}, 400), ({"hashes": [7]}, 422), ({"hashes": "a" * 40}, 422),
    ({"hashes": ["a" * 40], "backfill": "false"}, 422), ({"preset": "public"}, 422)])
def test_invalid_evaluation_selection_does_not_change_state(api, body, status):
    client, store = api
    admin = {"Authorization": f"Bearer {store.add_team('instructors', team_type="admin")}"}
    before = store.evaluations()
    assert client.put("/evaluations", json=body, headers=admin).status_code == status
    assert store.evaluations() == before
    # A misspelled scope must not silently schedule jobs for every submission.
    assert client.post("/evaluations/schedule", json={"submission": "missing"}, headers=admin).status_code == 422


@pytest.mark.parametrize("kind", ["test", "participant"])
def test_job_reruns_require_admin_even_for_own_submission(api, kind):
    client, store = api
    token = store.add_team("owner", team_type=kind)
    submission_id = store.add(token, "v1", "x.wasm", MODULE)
    finish_submission(store, submission_id, error="evaluation timed out")
    before = store.get(token, submission_id)
    [job] = before["jobs"]
    for path in (f"/evaluations/jobs/{job['id']}/rerun", "/evaluations/rerun-failed"):
        assert client.post(path, headers={"Authorization": f"Bearer {token}"}).status_code == 403
        assert store.get(token, submission_id) == before


@pytest.mark.parametrize("status", ["done", "failed"])
def test_admin_can_rerun_one_finished_job(api, status):
    client, store = api
    admin = {"Authorization": f"Bearer {store.add_team('instructors', team_type='admin')}"}
    submission_id = client.post("/submissions", files={"file": ("x.wasm", MODULE)}).json()["id"]
    finish_submission(store, submission_id, results=results(0.1) if status == "done" else None,
                      error="worker failed" if status == "failed" else None)
    [job] = client.get(f"/submissions/{submission_id}").json()["jobs"]
    response = client.post(f"/evaluations/jobs/{job['id']}/rerun", headers=admin)
    assert response.status_code == 200 and response.json() == {"scheduled": 1}
    [rerun] = client.get(f"/submissions/{submission_id}").json()["jobs"]
    assert rerun["status"] == "queued" and rerun["result"] is None and rerun["error"] is None
    assert client.post(f"/evaluations/jobs/{rerun['id']}/rerun", headers=admin).status_code == 409


@pytest.mark.parametrize("running", [False, True])
def test_admin_rerun_rejects_active_and_missing_jobs_without_changes(api, running):
    client, store = api
    admin = {"Authorization": f"Bearer {store.add_team('instructors', team_type='admin')}"}
    submission_id = client.post("/submissions", files={"file": ("x.wasm", MODULE)}).json()["id"]
    if running:
        store.claim_next()
    before = client.get(f"/submissions/{submission_id}").json()
    [job] = before["jobs"]
    assert client.post(f"/evaluations/jobs/{job['id']}/rerun", headers=admin).status_code == 409
    assert client.post("/evaluations/jobs/0/rerun", headers=admin).status_code == 404
    assert client.get(f"/submissions/{submission_id}").json() == before


def test_admin_can_rerun_all_failed_jobs(api):
    client, store = api
    admin = {"Authorization": f"Bearer {store.add_team('instructors', team_type='admin')}"}
    submission_id = client.post("/submissions", files={"file": ("x.wasm", MODULE)}).json()["id"]
    finish_submission(store, submission_id, error="worker failed")
    for expected in (1, 0):
        response = client.post("/evaluations/rerun-failed", headers=admin)
        assert response.status_code == 200 and response.json() == {"scheduled": expected}
    [job] = client.get(f"/submissions/{submission_id}").json()["jobs"]
    assert job["status"] == "queued"
