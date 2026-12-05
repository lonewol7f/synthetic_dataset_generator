# Code standards

1. Keep it simple. Solve the current problem and add an abstraction once a second real use needs it.
2. Follow the patterns already in the codebase before introducing new ones.
3. Write comments only when necessary, to explain why. Delete unused code; git keeps the history.
4. Be concise: a short README and plain text without emojis.
5. IMPORTANT: validate once at the edges (input files, config, environment variables, model output, external APIs) and trust the types inside.
6. Type every function and keep mypy strict. For unknown values, use `object` and narrow it.
7. Use Pydantic models for data that enters, leaves or moves between pipeline stages.
8. Read model names, thresholds, seeds and paths from config. Keep prompts as versioned files in `prompts/`.
9. Put logic in the library. The CLI and UI only collect input, call it and show results.
10. Make each pipeline stage runnable on its own: read records, return new records, and keep file access at its boundary.
11. Call every model through one client interface, so tests can use a stub and providers can be swapped.
12. Keep source chunk ID, model, prompt version and scores with each sample, and a reason with each rejected one.
13. Raise specific errors with a message that says how to fix them. Catch errors only where you can handle them.
14. Use `pathlib` for paths, `logging` for library messages and Typer output for the CLI.
15. Name modules and functions in snake_case, classes in PascalCase and constants in UPPER_SNAKE_CASE.