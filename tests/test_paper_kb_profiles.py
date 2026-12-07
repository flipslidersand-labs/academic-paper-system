"""User profile overrides of paper-kb (``<XDG_CONFIG_HOME or ~/.config>/paper-kb/profiles.toml``)."""

import httpx
import pytest

from academic_paper_cli import main

KEY = "sk-test-SECRET-key-123"  # gitleaks:allow (test dummy)
BODY = {"results": [{"paper_id": i, "page_start": 1, "snippet": "x" * 1000} for i in range(1, 6)]}


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.delenv("PAPER_PROFILE", raising=False)
    monkeypatch.setenv("PAPER_API_URL", "http://api.test")
    monkeypatch.setenv("PAPER_API_KEY", KEY)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # never the real one
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


@pytest.fixture
def profiles_file(tmp_path):
    """Write the profiles file under the (monkeypatched) XDG_CONFIG_HOME; returns its path."""
    path = tmp_path / "xdg" / "paper-kb" / "profiles.toml"
    path.parent.mkdir(parents=True)
    return path


def search(*argv, capsys, expect=0):
    seen: list[httpx.Request] = []

    def respond(request):
        seen.append(request)
        return httpx.Response(200, json=BODY)

    code = main(["search", "q", *argv], transport=httpx.MockTransport(respond))
    out, err = capsys.readouterr()
    assert code == expect, err
    return out, err, dict(seen[0].url.params) if seen else None


def test_override_of_a_bundled_profile_is_per_key(profiles_file, capsys):
    profiles_file.write_text('[pipe]\nlimit = 7\nmax_chars = 100000\n\n[agent]\nformat = "text"\n')
    out, _, params = search("--profile", "pipe", capsys=capsys)
    # limit and max_chars come from the file; mode and format stay at the bundled values
    assert (params["limit"], params["mode"], out.count("\n")) == ("7", "nugget", 5)
    assert out.startswith("[1 p.1]")
    out, _, params = search("--profile", "agent", capsys=capsys)
    assert (params["limit"], out.startswith("[1 p.1]")) == ("5", True)


def test_new_profile_name_is_selectable_and_falls_back_to_base_defaults(profiles_file, capsys, monkeypatch):
    profiles_file.write_text('[codex]\nmode = "hybrid"\nlimit = 2\n')
    out, _, params = search("--profile", "codex", capsys=capsys)
    assert (params["mode"], params["limit"], out.startswith("{")) == ("hybrid", "2", True)  # format: base json
    monkeypatch.setenv("PAPER_PROFILE", "codex")
    assert search(capsys=capsys)[2]["mode"] == "hybrid"
    search("--profile", "other", capsys=capsys, expect=2)  # still unknown


def test_no_file_means_bundled_profiles_only(capsys):
    _, _, params = search("--profile", "pipe", capsys=capsys)
    assert params["limit"] == "3"
    _, err, params = search("--profile", "codex", capsys=capsys, expect=2)
    assert params is None and "agent" in err and "pipe" in err


def test_file_is_read_only_when_a_profile_is_selected(profiles_file, capsys):
    profiles_file.write_text("not toml [")
    assert search(capsys=capsys)[2]["limit"] == "5"
    search("--profile", "agent", capsys=capsys, expect=2)


def test_precedence_argument_over_environment_over_file_profile(profiles_file, capsys, monkeypatch):
    profiles_file.write_text('[codex]\nlimit = 7\nformat = "text"\n\n[other]\nlimit = 8\n')
    out, _, params = search("--profile", "codex", capsys=capsys)
    assert (params["limit"], out.startswith("[1 p.1]")) == ("7", True)
    out, _, params = search("--profile", "codex", "--limit", "9", "--format", "json", capsys=capsys)
    assert (params["limit"], out.startswith("{")) == ("9", True)  # arguments beat the file
    monkeypatch.setenv("PAPER_PROFILE", "codex")
    assert search(capsys=capsys)[2]["limit"] == "7"  # the environment selects the file profile
    assert search("--profile", "other", capsys=capsys)[2]["limit"] == "8"  # --profile beats the environment


def test_config_dir_follows_xdg_then_home(profiles_file, tmp_path, capsys, monkeypatch):
    profiles_file.write_text("[codex]\nlimit = 7\n")
    assert search("--profile", "codex", capsys=capsys)[2]["limit"] == "7"
    elsewhere = tmp_path / "elsewhere" / "paper-kb"
    elsewhere.mkdir(parents=True)
    (elsewhere / "profiles.toml").write_text("[codex]\nlimit = 2\n")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "elsewhere"))
    assert search("--profile", "codex", capsys=capsys)[2]["limit"] == "2"
    home_dir = tmp_path / "home" / ".config" / "paper-kb"
    home_dir.mkdir(parents=True)
    (home_dir / "profiles.toml").write_text("[codex]\nlimit = 4\n")
    for unset in (None, "", "relative/dir"):  # unset, empty and relative values mean ~/.config
        if unset is None:
            monkeypatch.delenv("XDG_CONFIG_HOME")
        else:
            monkeypatch.setenv("XDG_CONFIG_HOME", unset)
        assert search("--profile", "codex", capsys=capsys)[2]["limit"] == "4"


@pytest.mark.parametrize(
    ("text", "mention"),
    [
        ("limit = SECRET\n", ""),  # TOML syntax error
        ('[agent]\napi_key = "SECRET"\n', "api_key"),
        ('[codex]\napi_url = "http://SECRET"\n', "api_url"),
        ('[codex]\nlimit = "SECRET"\n', "limit"),
        ("[codex]\nlimit = true\n", "limit"),
        ("[codex]\nlimit = 1.5\n", "limit"),
        ("[codex]\nlimit = 0\n", "limit"),
        ("[codex]\nlimit = 101\n", "limit"),
        ('[codex]\nmax_chars = "SECRET"\n', "max_chars"),
        ("[codex]\nmax_chars = -1\n", "max_chars"),
        ("[codex]\nmode = 1\n", "mode"),
        ('[codex]\nmode = "SECRET"\n', "mode"),
        ('[codex]\nformat = "SECRET"\n', "format"),
        ('stray = "x"\n', "stray"),  # not a table
        ("[codex.nested]\nlimit = 3\n", "nested"),  # nested table
        ("[other]\nlimit = 0\n", "other"),  # an invalid table fails the file even if it is not selected
    ],
)
def test_invalid_file_exits_2_with_a_fixed_message_and_no_values(text, mention, profiles_file, capsys):
    profiles_file.write_text(text)
    _, err, _ = search("--profile", "agent", capsys=capsys, expect=2)
    assert str(profiles_file) in err and mention in err
    assert "SECRET" not in err and KEY not in err and "Traceback" not in err


@pytest.mark.parametrize("case", ["bytes", "directory"])
def test_unreadable_file_exits_2(case, profiles_file, capsys):
    if case == "bytes":
        profiles_file.write_bytes(b"[codex]\nlimit = 3\n# \xff\xfe SECRET\n")
    else:
        profiles_file.mkdir()
    _, err, _ = search("--profile", "agent", capsys=capsys, expect=2)
    assert str(profiles_file) in err and "SECRET" not in err
