"""Read the TabPFN API token without ever hard-coding or printing it.

Order: environment variable TABPFN_TOKEN, then a gitignored file `api_keys.local` next to this script
containing a line `TABPFN_TOKEN=...`. Env TABPFN_KEYS_FILE can point to another such file.
"""
import os
from pathlib import Path

KEYFILE = Path(os.environ.get('TABPFN_KEYS_FILE') or Path(__file__).with_name('api_keys.local'))


def load_token(name='TABPFN_TOKEN'):
    tok = os.environ.get(name)
    if tok:
        return tok.strip()
    if KEYFILE.exists():
        for line in KEYFILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                if k.strip() == name and v.strip():
                    return v.strip().strip('"').strip("'")
    return None


def init_tabpfn():
    """Authenticate tabpfn-client. Raises a clear error if no token is available."""
    tok = load_token()
    if not tok:
        raise SystemExit(
            'No TabPFN token found. Put a line  TABPFN_TOKEN=<your key>  into '
            f'{KEYFILE.name} (gitignored) or export TABPFN_TOKEN. The key is never printed or committed.')
    import tabpfn_client
    tabpfn_client.set_access_token(tok)
    return tabpfn_client
