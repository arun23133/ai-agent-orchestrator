# Changelog

## 0.2.0
- Major feature expansion (see README feature list): new modules, CLI
  subcommands/flags, expanded test suite, GitHub Actions CI.
- Input validation, logging/error handling and type hints throughout.
- Still Python standard library only; no new dependencies.

## 0.1.0
- Initial release.

## Unreleased
- QA audit pass: timeouts no longer block on the timed-out thread,
  calculator bounds/errors, memory-write failures are not retried, config
  `memory_db` honoured by the CLI, `python -m ai_agent_orchestrator`,
  expanded test suite (59 tests).
