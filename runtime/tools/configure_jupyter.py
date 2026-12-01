"""Install workshop UI/config fragments without changing authentication."""
import json
from pathlib import Path


def install(app_dir=None, config_dir=Path('/opt/workshop-jupyter')):
    if app_dir is None:
        from jupyterlab.commands import get_app_dir
        app_dir = get_app_dir()
    path = Path(app_dir) / 'settings' / 'overrides.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = json.loads(path.read_text()) if path.exists() else {}
    settings.setdefault('@jupyterlab/apputils-extension:notification', {})['fetchNews'] = 'false'
    path.write_text(json.dumps(settings, indent=2) + '\n')
    config_dir = Path(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / 'jupyter_server_config.py'
    fragment = 'from tools.jupyter_runtime_config import configure\nconfigure(c)\n'
    if path.exists() and path.read_text() != fragment:
        raise ValueError('Refusing to overwrite another Jupyter configuration')
    path.write_text(fragment)


if __name__ == '__main__':
    install()
