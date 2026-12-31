import os
import runpy
import sys
from unittest.mock import MagicMock, sentinel

import pytest

file_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "../_temp")
os.system(f"mkdir {file_path}")


@pytest.mark.parametrize(
    "file",
    [
        file
        for file in os.listdir(os.path.dirname(os.path.realpath(__file__)))
        if file.endswith(".py") and not file.startswith(".") and not file.startswith("test_")
    ],
)
def test_demo(file):
    file_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), file)

    assert os.system(f"python3 {file_path} test") == 0


def test_version_script_uses_auth_token(monkeypatch):
    # Run the release script with a fake github module so no network is used
    fake_github = MagicMock()
    fake_github.Auth.Token.return_value = sentinel.token
    fake_github.Github.side_effect = RuntimeError("stop after constructor")
    monkeypatch.setitem(sys.modules, "github", fake_github)
    monkeypatch.setattr(sys, "argv", ["version.py", "test-token"])

    version_path = os.path.join(
        os.path.dirname(os.path.realpath(__file__)),
        "..",
        ".github",
        "scripts",
        "version.py",
    )
    with pytest.raises(RuntimeError, match="stop after constructor"):
        runpy.run_path(version_path, run_name="__main__")

    fake_github.Github.assert_called_once_with(auth=sentinel.token)
    fake_github.Auth.Token.assert_called_once_with("test-token")
