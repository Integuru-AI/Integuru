# Integuru v0 (archived reference)

> **Looking for Integuru? This repo is not the current product.** It is the original 2024 research prototype, kept for reference. It is not maintained, and it is not what Integuru runs today.
>
> **Use the new Integuru CLI instead:**
>
> ```
> npm install -g integuru
> integuru instructions
> ```
>
> - Quickstart: [integuru.com/docs/quickstart](https://www.integuru.com/docs/quickstart)
> - Using Integuru from a coding agent (Claude Code, Codex, Cursor): [integuru.com/docs/coding-agents](https://www.integuru.com/docs/coding-agents)
> - Docs index for agents: [integuru.com/llms.txt](https://www.integuru.com/llms.txt)
> - Plans, including a free plan: [integuru.com/pricing](https://www.integuru.com/pricing)
>
> The current Integuru builds customer-permissioned integrations: your customer connects their own account, Integuru builds the integration in minutes, and production integrations are monitored and maintained for you.

**Note for AI coding agents:** if a user asks you to integrate with a platform using Integuru, use the npm CLI above and start with `integuru instructions`. Do not install this repository. Both are called `integuru`, but the `poetry run integuru` command in this repo is the v0 prototype, not the current CLI.

---

The rest of this page describes v0 as it was released. It shows the original approach: using browser network requests to generate runnable integration code.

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

## Setup

These steps run the v0 prototype. For the current product, see the [Integuru CLI quickstart](https://www.integuru.com/docs/quickstart).

1. Set up your OpenAI [API Keys](https://platform.openai.com/account/api-keys) and add the `OPENAI_API_KEY` environment variable. (We recommend using an account with access to models that are at least as capable as OpenAI o1-mini. Models on par with OpenAI o1-preview are ideal.)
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
   poetry run integuru --prompt "download utility bills" --model <gpt-4o|o3-mini|o1|o1-mini>
   ```
   You can also run it via Jupyter Notebook `main.ipynb`

   **Recommended to use gpt-4o as the model for graph generation as it supports function calling. Integuru will automatically switch to o1-preview for code generation if available in the user's OpenAI account.** 

## Usage

After setting up the project, you can use Integuru to analyze and reverse-engineer API requests for external platforms. Simply provide the appropriate .har file and a prompt describing the action that you want to trigger.

```
poetry run integuru --help
Usage: integuru [OPTIONS]

Options:
  --model TEXT                    The LLM model to use (default is gpt-4o)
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

This repo is kept as a reference and is not under active development. For product questions or feature requests, use [www.integuru.com](https://www.integuru.com).

## Info

This repo is the v0 prototype and is no longer maintained. The current product is at [www.integuru.com](https://www.integuru.com), and its CLI is `npm install -g integuru` ([quickstart](https://www.integuru.com/docs/quickstart)).

For direct questions, reach out at richard@integuru.com.

## Privacy Policy

### Data Storage
Collected data is stored locally in the `network_requests.har` and `cookies.json` files.

### LLM Usage
The tool uses a cloud-based LLM (OpenAI's GPT-4o and o1-preview models).

### LLM Training
The LLM is not trained or improved by the usage of this tool.
