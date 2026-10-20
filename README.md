# Integuru v0

This repo contains the earliest version of the Integuru agent we released publicly. It shows the original approach: using browser network requests to generate runnable integration code for platforms without official APIs.

We've kept building since then. The newest version of Integuru is available at [www.integuru.com](https://www.integuru.com).

## Integuru v0 in Action

![Integuru in action](./integuru_demo.gif)

## What Integuru v0 Does

You use ```create_har.py``` to generate a file containing all browser network requests, a file with the cookies, and write a prompt describing the action triggered in the browser. The agent outputs runnable Python code that hits the platform's internal endpoints to perform the desired action.

## How It Works

Let's assume we want to download utility bills:

1. The agent identifies the request that downloads the utility bills.
   For example, the request URL might look like this:
   ```
   https://www.example.com/utility-bills?accountId=123&userId=456
   ```
2. It identifies parts of the request that depend on other requests.
   The above URL contains dynamic parts (accountId and userId) that need to be obtained from other requests.
   ```
   accountId=123 userId=456
   ```
3. It finds the requests that provide these parts and makes the download request dependent on them. It also attaches these requests to the original request to build out a dependency graph.
   ```
   GET https://www.example.com/get_account_id
   GET https://www.example.com/get_user_id
   ```
4. This process repeats until the request being checked depends on no other request and only requires the authentication cookies.
5. The agent traverses up the graph, starting from nodes (requests) with no outgoing edges until it reaches the master node while converting each node to a runnable function.

## Features

- Generate a dependency graph of requests to make the final request that performs the desired action.
- Allow input variables (for example, choosing the YEAR to download a document from). This is currently only supported for graph generation. Input variables for code generation coming soon!
- Generate code to hit all requests in the graph to perform the desired action.

## Supported LLM Providers

| Provider | Models | API Key Env Var |
|----------|--------|-----------------|
| **OpenAI** (default) | `gpt-4o`, `o1-preview`, etc. | `OPENAI_API_KEY` |
| **[MiniMax](https://www.minimax.io)** | `MiniMax-M3.1-Flash` (default), `MiniMax-M3` (code generation) | `MINIMAX_API_KEY` |

The provider is auto-detected from available API keys, or can be set explicitly with `--llm-provider`.

## Setup

1. Set up your LLM API key:
   - **OpenAI**: Set up your [API Keys](https://platform.openai.com/account/api-keys) and add the `OPENAI_API_KEY` environment variable.
   - **MiniMax**: Get an API key from [MiniMax Platform](https://platform.minimax.io) and set the `MINIMAX_API_KEY` environment variable.

   (We recommend using models at least as capable as OpenAI o1-mini. MiniMax uses MiniMax-M3.1-Flash by default.)
2. Install Python requirements via poetry:
   ```
   poetry install
   ```
3. Open a poetry shell:
   ```
   poetry shell
   ```
4. Register the Poetry virtual environment with Jupyter:
   ```
   poetry run ipython kernel install --user --name=integuru
   ```
5. Run the following command to spawn a browser:
   ```
   poetry run python create_har.py
   ```
   Log into your platform and perform the desired action (such as downloading a utility bill).
6. Run Integuru:
   ```
   # Using OpenAI (default)
   poetry run integuru --prompt "download utility bills" --model <gpt-4o|o3-mini|o1|o1-mini>

   # Using MiniMax
   poetry run integuru --prompt "download utility bills" --llm-provider minimax
   ```
   You can also run it via Jupyter Notebook `main.ipynb`

   **Recommended to use gpt-4o (OpenAI) or MiniMax-M3.1-Flash (MiniMax) as the model for graph generation as they support function calling. Integuru will automatically switch to the alternate model for code generation (MiniMax-M3 for MiniMax).**

   Use `--model <model-id>` to select an explicit model; custom and legacy IDs are passed through unchanged.

## Usage

After setting up the project, you can use Integuru to analyze and reverse-engineer API requests for external platforms. Simply provide the appropriate .har file and a prompt describing the action that you want to trigger.

```
poetry run integuru --help
Usage: integuru [OPTIONS]

Options:
  --model TEXT                    The LLM model to use (default depends on
                                  provider)
  --prompt TEXT                   The prompt for the model  [required]
  --har-path TEXT                 The HAR file path (default is
                                  ./network_requests.har)
  --cookie-path TEXT              The cookie file path (default is
                                  ./cookies.json)
  --max_steps INTEGER             The max_steps (default is 20)
  --input_variables <TEXT TEXT>...
                                  Input variables in the format key value
  --generate-code                 Whether to generate the full integration
                                  code
  --llm-provider [openai|minimax] LLM provider to use (auto-detected from
                                  API keys if not set)
  --help                          Show this message and exit.
```


## Running Unit Tests

To run unit tests using `pytest`, use the following command:

```
poetry run pytest
```

## Continuous Integration (CI) Workflow

This repository includes a CI workflow using GitHub Actions. The workflow is defined in the `.github/workflows/ci.yml` file and is triggered on each push and pull request to the `main` branch. The workflow performs the following steps:

1. Checks out the code.
2. Sets up Python 3.12.
3. Installs dependencies using `poetry`.
4. Runs tests using `pytest`.

## Note on 2FA

When the destination site uses two-factor authentication (2FA), the workflow remains the same. Ensure that you complete the 2FA process and obtain the cookies/auth tokens/session tokens after 2FA. These tokens will be used in the workflow.


## Demo

[![Demo Video](http://markdown-videos-api.jorgenkh.no/youtube/7OJ4w5BCpQ0)](https://www.youtube.com/watch?v=7OJ4w5BCpQ0)

## Contributing

Contributions to improve Integuru are welcome. Please feel free to submit issues or pull requests on the project's repository.

## Info

Integuru is now at [Integuru.com](https://www.integuru.com). If you're looking for new integrations or the current version of the agent, visit [www.integuru.com](https://www.integuru.com).

For direct questions, reach out at richard@integuru.com.

## Privacy Policy

### Data Storage
Collected data is stored locally in the `network_requests.har` and `cookies.json` files.

### LLM Usage
The tool uses a cloud-based LLM. Supported providers: OpenAI (GPT-4o, o1-preview) and [MiniMax](https://www.minimax.io) (MiniMax-M3.1-Flash, MiniMax-M3).

### LLM Training
The LLM is not trained or improved by the usage of this tool.
