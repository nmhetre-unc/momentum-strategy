"""
A tool-calling research agent over the backtest service (src/qbt_service).

A local model served by Ollama answers questions by calling the service's
endpoints through five tools (qbt_agent.tools); every number in an
answer should come from a tool result, never from the model.
"""
