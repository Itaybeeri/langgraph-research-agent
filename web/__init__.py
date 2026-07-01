"""A small self-hosted web portal for the research agent.

Streams the agent's steps (plan / search / reason / write) to the browser over
Server-Sent Events and renders the final answer as Markdown. No external login
or service required -- it drives the same compiled graph the CLI uses.
"""
