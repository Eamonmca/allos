"""Local transcript explorer. Only launching the app requires Streamlit."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

__all__ = ["launch", "read_gene"]


def read_gene(
    path,
    gene,
    *,
    layer="counts",
    gene_column="gene_symbol",
    transcript_column=None,
    gtf=None,
    basis=None,
):
    """Read one gene from a transcript H5AD, retaining all observations and isoforms.

    Use layer="X" for raw counts in .X. By default transcript IDs come from
    .var_names. Supply a GTF for external models and basis for an .obsm key.
    This uses the dashboard reader without starting a server.
    """
    from ._data import load_gene, open_index

    index = open_index(path, gene_column, transcript_column, gtf)
    return load_gene(index, gene, layer, gtf, basis)


def _path(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find local file {path}.")
    return str(path)


def _snapshot(data, stack):
    """Keep the caller's obs and var unchanged while writing a session copy."""
    from inspect import signature

    print(
        "Writing a private temporary H5AD for this session. "
        "It will be removed when the dashboard stops.",
        flush=True,
    )
    folder = stack.enter_context(TemporaryDirectory(prefix="allos-"))
    snapshot = Path(folder) / "session.h5ad"
    snapshot.touch(mode=0o600)
    if "convert_strings_to_categoricals" in signature(data.write_h5ad).parameters:
        data.write_h5ad(snapshot, convert_strings_to_categoricals=False)
    else:
        # AnnData 0.11 can categorise columns in place on write.
        data.copy().write_h5ad(snapshot)
    return snapshot


def _serve(profile, port):
    # Avoid inheriting settings from an older dashboard session.
    env = {k: v for k, v in os.environ.items() if not k.startswith("ALLOS_")}
    env["ALLOS_DASHBOARD"] = json.dumps(profile)
    env["ALLOS_GTF_CACHE"] = os.getenv("ALLOS_GTF_CACHE", str(Path.cwd() / ".allos-cache" / "gtf"))
    env["MPLBACKEND"] = "Agg"
    app = Path(__file__).with_name("_app.py")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app),
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--server.headless=true",
            "--server.fileWatcherType=none",
            "--server.enableXsrfProtection=true",
            "--server.enableStaticServing=false",
            "--browser.gatherUsageStats=false",
            "--client.toolbarMode=minimal",
            "--theme.base=light",
            "--theme.primaryColor=#006c74",
            "--theme.backgroundColor=#ffffff",
            "--theme.secondaryBackgroundColor=#f3f6f9",
            "--theme.textColor=#1f374b",
            "--theme.showWidgetBorder=true",
            "--theme.borderColor=#dbe4eb",
            "--theme.sidebar.backgroundColor=#f5f8f9",
            "--theme.sidebar.secondaryBackgroundColor=#ffffff",
        ],
        env=env,
        check=True,
    )


def launch(
    data=None,
    *,
    example=None,
    manifest=None,
    gtf=None,
    layer=None,
    gene_column=None,
    transcript_column=None,
    groupby=None,
    replicate=None,
    gene=None,
    port=8501,
):
    """Start the dashboard on 127.0.0.1 and wait until stopped with Ctrl+C.

    With no input, use the bundled E18 mouse brain example. Pass a transcript
    H5AD path, AnnData object, example name via example=, or saved JSON profile
    via manifest=. Choose a layer of raw counts, e.g. layer="X" for .X.

    Paths and backed AnnData objects use the file on disk. In-memory AnnData
    is written to a private temporary H5AD, removed when the server exits.
    For large datasets, pass a path to avoid making a snapshot.
    """
    from ._profiles import EXAMPLES, read_profile

    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Choose a port between 1 and 65535.")
    if sum(x is not None for x in (data, example, manifest)) > 1:
        raise ValueError("Choose one of data, example or manifest.")
    if example is not None and example not in EXAMPLES:
        raise ValueError(f"Choose an example from {', '.join(EXAMPLES)}.")
    fields = dict(layer=layer, gene_column=gene_column, transcript_column=transcript_column)
    if data is None and (gtf is not None or any(v is not None for v in fields.values())):
        raise ValueError("GTF and count mapping options require a local dataset.")
    fields.update(groupby=groupby, replicate=replicate, gene=gene)
    if find_spec("streamlit") is None or find_spec("scanpy") is None:
        raise ImportError(
            "Install the dashboard extra with python -m pip install "
            "'allos[dashboard] @ git+https://github.com/Eamonmca/allos.git@dashboard'"
        )

    with ExitStack() as stack:
        if manifest is not None:
            profile = read_profile(_path(manifest))
        elif data is None:
            profile = {"source": example or "e18"}
        else:
            from anndata import AnnData

            profile = {"source": "h5ad"}
            if gtf is not None:
                profile["gtf"] = _path(gtf)
            if isinstance(data, AnnData):
                if data.isbacked:
                    if data.is_view:
                        raise ValueError("Use .to_memory() to launch a subset of a backed AnnData.")
                    print(
                        "Using the saved H5AD. Unsaved metadata changes are excluded.", flush=True
                    )
                    data = data.filename
                else:
                    data = _snapshot(data, stack)
                    profile["_temporary"] = True
            profile["data"] = _path(data)
        profile.update({k: v for k, v in fields.items() if v is not None})
        _serve(profile, port)


def main(argv=None):
    """Run the allos command-line interface."""
    from ._profiles import EXAMPLES

    parser = argparse.ArgumentParser(prog="allos")
    commands = parser.add_subparsers(dest="command", required=True)
    view = commands.add_parser("dashboard", help="Open the local transcript explorer")
    source = view.add_mutually_exclusive_group()
    source.add_argument("path", nargs="?", metavar="FILE.h5ad")
    source.add_argument("--data", metavar="FILE.h5ad", help="Transcript count file")
    source.add_argument("--manifest", metavar="FILE.json", help="Saved dashboard profile")
    source.add_argument("--example", choices=EXAMPLES, help="Bundled mouse dataset (default e18)")
    view.add_argument("--gtf", help="Optional .gtf or .gtf.gz transcript annotation")
    view.add_argument("--layer", help="Raw count layer, or X for .X")
    view.add_argument("--gene-column", help="Column of gene symbols in .var")
    view.add_argument("--transcript-column", help="Transcript ID column (default .var_names)")
    view.add_argument("--groupby", help="Grouping column in .obs")
    view.add_argument("--replicate", help="Biological replicate column in .obs")
    view.add_argument("--gene", help="Initial gene symbol")
    view.add_argument("--port", type=int, default=8501, help="Local port (default 8501)")
    options = vars(parser.parse_args(argv))
    options.pop("command")
    options["data"] = options.pop("path") or options["data"]
    try:
        launch(**options)
    except KeyboardInterrupt:
        return
    except (ImportError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        view.error(str(error))
