# AI agent notes

An AI agent uses a language model to choose its next action, often by calling tools, and repeats until the goal is met. A fixed workflow follows a predetermined path instead, which makes it more predictable but less flexible.

Tool calling works by giving the model a name, description and argument schema for each function. The model replies with the function and arguments it wants, and the application, not the model, runs it and returns the result.

Common agent failures include endless loops, invalid tool arguments and acting on malicious instructions hidden in retrieved text. Typical safeguards are step limits, argument validation and treating tool output as untrusted data.
