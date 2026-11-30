"""Command-line interface for the AI Agent."""
import os
import sys
import asyncio
from typing import List, Optional, Dict, Any
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from .agent import AIAgent
from .config import settings
from .exceptions import AIAgentError

app = typer.Typer(
    name="aiagent",
    help="AI Agent - An intelligent assistant that consults multiple AI services.",
    add_completion=False,
)

console = Console()

def print_error(message: str) -> None:
    """Print an error message."""
    console.print(f"[bold red]Error:[/] {message}")

def print_success(message: str) -> None:
    """Print a success message."""
    console.print(f"[bold green]Success:[/] {message}")

def print_warning(message: str) -> None:
    """Print a warning message."""
    console.print(f"[bold yellow]Warning:[/] {message}")

@app.command()
def ask(
    query: str = typer.Argument(..., help="Your question or prompt"),
    providers: List[str] = typer.Option(
        None, "--provider", "-p",
        help="AI providers to use (e.g., openai, deepseek)"
    ),
    model: Optional[str] = typer.Option(
        None, "--model", "-m",
        help="Model to use (default: provider's default)"
    ),
    temperature: float = typer.Option(
        0.7, "--temperature", "-t",
        help="Sampling temperature (0-2, higher is more creative)",
        min=0.0,
        max=2.0
    ),
    max_tokens: int = typer.Option(
        1000, "--max-tokens", "-n",
        help="Maximum number of tokens to generate",
        min=1
    ),
    raw: bool = typer.Option(
        False, "--raw", "-r",
        help="Output raw response without formatting"
    )
) -> None:
    """Ask a question to the AI agent."""
    try:
        # Initialize the agent
        agent = AIAgent(providers=providers or None)
        
        if not agent.providers:
            print_error("No valid providers available. Please check your API keys.")
            raise typer.Exit(1)
        
        # Show progress
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
        ) as progress:
            task = progress.add_task("Thinking...", total=None)
            
            # Prepare parameters
            params = {
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if model:
                params["model"] = model
            
            # Get response
            response = agent.ask(query, **params)
            
            # Update progress
            progress.update(task, completed=1)
        
        # Display results
        if raw:
            console.print_json(data=response)
        else:
            for provider, outcome in response["results"].items():
                if not outcome["success"]:
                    console.print(f"[bold red]{provider.upper()}:[/] {outcome['error']}")
                else:
                    result = outcome["response"]
                    console.print(Panel(
                        Markdown(result["content"]),
                        title=f"{provider.upper()} ({result.get('model', 'N/A')})",
                        border_style="blue"
                    ))
                    
                    # Show token usage if available
                    if "usage" in result:
                        usage = result["usage"]
                        console.print(
                            f"[dim]Tokens: {usage.get('prompt_tokens', '?')} prompt, "
                            f"{usage.get('completion_tokens', '?')} completion, "
                            f"{usage.get('total_tokens', '?')} total"
                        )
                    console.print()
    
    except Exception as e:
        print_error(str(e))
        raise typer.Exit(1)

@app.command()
def remember(
    content: str = typer.Argument(..., help="Content to remember"),
    source: str = typer.Option(
        "user", "--source", "-s",
        help="Source of the information"
    ),
    metadata: List[str] = typer.Option(
        None, "--metadata", "-m",
        help="Metadata as key=value pairs"
    )
) -> None:
    """Save information to the knowledge base."""
    try:
        # Parse metadata
        metadata_dict = {}
        if metadata:
            for item in metadata:
                if "=" in item:
                    key, value = item.split("=", 1)
                    metadata_dict[key] = value
        
        # Initialize the agent
        agent = AIAgent()
        
        # Save to knowledge base
        item_id = agent.remember(content, source=source, metadata=metadata_dict)
        print_success(f"Saved to knowledge base with ID: {item_id}")
    
    except Exception as e:
        print_error(str(e))
        raise typer.Exit(1)

@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(
        5, "--top-k", "-k",
        help="Maximum number of results to return",
        min=1
    ),
    threshold: float = typer.Option(
        0.5, "--threshold", "-t",
        help="Minimum similarity score (0-1)",
        min=0.0,
        max=1.0
    )
) -> None:
    """Search the knowledge base."""
    try:
        # Initialize the agent
        agent = AIAgent()
        
        # Search knowledge base
        results = agent.search_knowledge(query, top_k=top_k, threshold=threshold)
        
        if not results:
            console.print("[yellow]No matching results found.[/]")
            return
        
        # Display results in a table
        table = Table(
            title=f"Knowledge Base Search Results (showing {len(results)} of {len(results)})",
            show_header=True,
            header_style="bold blue"
        )
        table.add_column("ID")
        table.add_column("Similarity")
        table.add_column("Content", max_width=80, overflow="fold")
        table.add_column("Source")
        
        for item in results:
            table.add_row(
                item['id'][:8] + "...",
                f"{item['similarity']:.2f}",
                item['content'][:100] + ("..." if len(item['content']) > 100 else ""),
                item.get('source', 'N/A')
            )
        
        console.print(table)
    
    except Exception as e:
        print_error(str(e))
        raise typer.Exit(1)

@app.command()
def clear() -> None:
    """Clear the knowledge base."""
    if typer.confirm("Are you sure you want to clear the knowledge base? This cannot be undone."):
        try:
            agent = AIAgent()
            agent.clear_knowledge()
            print_success("Knowledge base cleared")
        except Exception as e:
            print_error(str(e))
            raise typer.Exit(1)

@app.command()
def config() -> None:
    """Show current configuration."""
    try:
        # Display configuration
        console.print("[bold]AI Agent Configuration[/]")
        console.print(f"[bold]Cache directory:[/] {settings.cache.path}")
        console.print(f"[bold]Knowledge base:[/] {settings.knowledge_base.path}")
        
        # Show available providers
        console.print("\n[bold]Available providers:[/]")
        for provider in ["openai", "deepseek", "anthropic", "groq"]:
            key = settings.get_provider_api_key(provider)
            status = "[green]configured[/]" if key else "[red]not configured[/]"
            console.print(f"  • {provider}: {status}")
        
        console.print("\nTo set up API keys, create a .env file in the project root.")
    
    except Exception as e:
        print_error(str(e))
        raise typer.Exit(1)

def main() -> None:
    """Main entry point for the CLI."""
    try:
        app()
    except KeyboardInterrupt:
        print_error("Operation cancelled by user")
        raise typer.Exit(1)
    except Exception as e:
        print_error(f"An unexpected error occurred: {str(e)}")
        if os.getenv("DEBUG"):
            import traceback
            traceback.print_exc()
        raise typer.Exit(1)

if __name__ == "__main__":
    main()
