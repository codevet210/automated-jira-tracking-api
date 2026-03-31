import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Force UTF-8 output so Rich spinner characters don't crash on Windows CP1252
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn, TextColumn

from app.config import settings
from app.jira_client import JiraClient
from app.embeddings import TicketVectorStore

console = Console()
logging.basicConfig(level=logging.WARNING)


@click.command()
@click.option("--project", default=None, help="Project key (default from .env)")
@click.option("--dry-run", is_flag=True, default=False)
def main(project, dry_run):
    """Bulk-index Jira tickets for semantic search."""
    target = project or settings.jira_project_key
    console.print(f"\n[bold blue]Indexing project:[/bold blue] {target}\n")

    jira = JiraClient(settings.jira_base_url, settings.jira_email, settings.jira_api_token)
    store = TicketVectorStore()

    with Progress(SpinnerColumn(), TextColumn("{task.description}"), TimeElapsedColumn(), console=console) as p:
        task = p.add_task("Fetching from Jira …")
        raw = jira.get_project_issues(target)
        tickets = [jira.normalise_issue(i) for i in raw]
        p.update(task, description=f"Fetched {len(tickets)} tickets. Embedding …")
        if not dry_run:
            store.index_tickets(tickets)
            p.update(task, description=f"[green]Done — {len(tickets)} tickets indexed.[/green]")
        else:
            p.update(task, description=f"Dry run — {len(tickets)} tickets fetched (not written).")

    console.print(f"\nIndexing complete.\n")


if __name__ == "__main__":
    main()
