from typing import Final

from litellm.litellm_core_utils.exec_fallback import POSIX_SHELL, through_posix_shell


def test_a_bare_command_reaches_sh_as_the_file_found_on_path(tmp_path):
    script: Final = tmp_path / "greet"
    script.write_text('echo "hello $1"\n')
    script.chmod(0o755)

    assert through_posix_shell(("greet", "world"), str(tmp_path)) == (POSIX_SHELL, str(script), "world")
