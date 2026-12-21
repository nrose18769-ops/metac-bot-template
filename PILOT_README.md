# Pilot forecasting bot: setup guide

This bot enters Metaculus's FutureEval bot tournament (a US$50,000 prize pool
each season) and the fortnightly MiniBench rounds. It is Metaculus's own
template bot plus a few changes:

- **A panel of three AI models** (Claude, Gemini and GPT by default) forecasts
  every question, and the bot averages their answers.
- **Sensible limits**: yes/no forecasts stay between 3% and 97%, and every
  multiple-choice option keeps at least 1%.
- **Research from two sources** for each question: AskNews news search and a
  free web search.
- **A log of every run**: a table on the run's page in GitHub, and a log file
  kept for 90 days.
- **Health alerts**: if a question can't be forecast or a model keeps failing,
  the run goes red and GitHub emails you.
- **A safety switch**: nothing is sent to Metaculus until you turn publishing
  on.

**Who does what.** Nathan owns the accounts, the keys and the budget, so the
bot enters in his name. His son is the bot's coach: he checks it runs, studies
the questions it got wrong once they resolve, and proposes changes. Steps 1 to
8 below are Nathan's (with his son alongside if he likes); the weekly routine
is the coach's.

Setup takes about an hour. You need a computer with a web browser; you don't
need to install anything.

## The rules you must follow

The tournament's rules are strict about humans:

- **No human in the loop.** Never type in, copy or adjust a forecast, and never
  feed the bot your own view on a question that is still open.
- **Change the bot only between questions**, based on questions that have
  already resolved.
- **One prize-eligible bot per person.** This one is Nathan's.
- Every forecast must come with the bot's reasoning. The bot does this for you:
  it posts its reasoning as a private comment.
- Winners must share their code or a description of the bot, and let
  Metaculus inspect it.

## What you'll set up

| Account | What it's for | Cost |
|---|---|---|
| GitHub | Holds the bot's code and runs it every 20 minutes | Free |
| Metaculus (your own account, plus a bot account inside it) | Where the bot reads questions and submits forecasts | Free |
| OpenRouter | One key that reaches Claude, Gemini and GPT | Prepaid credit; aim for about US$20 a month |
| AskNews | News search for the bot's research | Free for tournament bots |

Nathan decides how much credit to buy: he owns the budget.

## Step 1: Make your copy of the template

1. Create a free GitHub account at [github.com](https://github.com) if you
   don't have one.
2. Open [Metaculus's template bot](https://github.com/Metaculus/metac-bot-template)
   and click **Fork** (top right), then **Create fork**. Your copy is public,
   which keeps GitHub's running time free.

## Step 2: Add the pilot files

You'll need the folder of bot files: `pilot_bot.py`,
`bot_config.toml`, `PILOT_README.md` (this guide), `pilot_bot.yaml` (the
workflow that runs the bot) and a `tests` folder.

1. In your fork, click **Add file → Upload files**.
2. Drag in `pilot_bot.py`, `bot_config.toml`, `PILOT_README.md` and the
   `tests` folder, then click **Commit changes**.
3. Add the workflow file. Click **Add file → Create new file**, and type this
   name exactly: `.github/workflows/pilot_bot.yaml` (typing the slashes makes
   the folders). Open `pilot_bot.yaml` from your folder in Notepad, copy all of
   it, paste it into GitHub, and click **Commit changes**.

## Step 3: Get your keys

**Metaculus bot token**

1. Sign up at [metaculus.com](https://www.metaculus.com) with your own name.
2. Go to [FutureEval: participate](https://www.metaculus.com/futureeval/participate/),
   create your bot account, and copy its token.
3. Fill in the first section of the
   [participation form](https://forms.gle/aQdYMq9Pisrf1v7d8). It's required
   before the bot submits forecasts, and the same form is where you apply for
   free AI credits. Say you're building a three-model panel bot.

**OpenRouter key**

1. Sign up at [openrouter.ai](https://openrouter.ai).
2. If Metaculus grants you credits, they arrive here. Otherwise add prepaid
   credit, and leave automatic top-up off.
3. Create a key at [openrouter.ai/keys](https://openrouter.ai/keys). Set a
   credit limit on the key (for example US$20) so it can never spend more.

**AskNews (free news search)**

AskNews gives tournament bots free credits. Ask on the
[Metaculus Discord](https://discord.com/invite/NJgCC2nDfh) or email
contact@asknews.app, saying you're entering the Metaculus bot tournament. Then
create API credentials in your AskNews account: you'll get a client ID and a
secret. The bot runs without AskNews (it still has the free web search), but
its research is better with it.

## Step 4: Give the keys to GitHub

Keys go in GitHub's locked secrets store, never in a file.

1. In your fork, open **Settings → Secrets and variables → Actions**.
2. Click **New repository secret** for each of these (names exactly as shown):

| Name | Value |
|---|---|
| `METACULUS_TOKEN` | Your bot account's token |
| `OPENROUTER_API_KEY` | Your OpenRouter key |
| `ASKNEWS_CLIENT_ID` | Your AskNews client ID |
| `ASKNEWS_SECRET` | Your AskNews secret |

Never paste a key anywhere else: not in a file, a chat or an email.

## Step 5: Turn on GitHub Actions, and turn off the template's own bot

1. Open the **Actions** tab and click **I understand my workflows, go ahead
   and enable them**.
2. Turn off the template's own forecasting, so only the pilot bot forecasts.
   In the list on the left, click **Forecast on new AI tournament questions**,
   then the **...** button (top right) → **Disable workflow**. Do the same for
   **Forecast on Metaculus Cup**.

The pilot bot checks this on every run and goes red if either is still on.

## Step 6: Test it

1. In **Actions**, click **Pilot bot → Run workflow**, choose **check**, and
   click the green **Run workflow** button.
2. When it finishes (a minute or two), click the run and read the table. Every
   line should say **ok**. Each model's line shows what the test cost: if a
   cost shows as US$0.0000, its price isn't being counted, so ask Claude to
   check the prices in `bot_config.toml`.
3. Run it again with **test_questions**. This forecasts 3 of Metaculus's
   practice questions and sends nothing. The table shows each model's
   forecast and the bot's final answer.

If anything fails, the run page says what went wrong. The most common causes
are a secret with a typo in its name, or no credit on OpenRouter.

## Step 7: Add your son as a helper

So your son can run the bot, read its results and edit its settings, add him
to your fork: **Settings → Collaborators → Add people**, and type his GitHub
username (he makes a free GitHub account first). He accepts the email invite.
He can't see or change the keys, which stay with you. GitHub emails you, not
him, when a run fails, so forward those or ask him to check **Actions**
weekly.

## Step 8: Switch it on

When the season opens (Metaculus hasn't announced Spring 2027 yet; last year's
opened on 5 January):

1. Open **Settings → Secrets and variables → Actions → Variables** tab →
   **New repository variable**.
2. Name: `PILOT_PUBLISH`, value: `true`. Click **Add variable**.

From then on, the bot checks for new questions every 20 minutes, forecasts
each question once, and submits its forecasts. To check that forecasts land,
run **Pilot bot** by hand with **test_questions**: with publishing on, it
submits 3 forecasts to Metaculus's practice tournament. Then, on Metaculus, go
to your name → **Settings → My Forecasting Bots → Switch to bot account** and
open one of the questions. The bot's reasoning is under the **Private**
comments tab.

To pause the bot, change `PILOT_PUBLISH` to `false`.

## The coach's weekly routine (about 1 to 2 hours)

1. **Check it ran.** In **Actions → Pilot bot**, runs should be green. A red
   run means a problem, and GitHub emails you about it. Click it to see what
   failed.
2. **Check the spending.** Each run's table shows its cost, and your
   OpenRouter page shows the month's total.
3. **Review resolved questions.** Turn on the weekly review: add a repository
   variable `REVIEW_BOT_ENABLED` with the value `true`. Each Monday, the
   **Review recent forecasts** workflow scores the bot's resolved questions,
   free. Pick the 3 worst misses and work out why: did the research miss
   something, did the models misread the question, or did they all lean the
   same wrong way?
4. **Propose one change** to Nathan, for example a different model, another
   research source, or a change to a setting in `bot_config.toml`. Claude can
   make the change for you.

Keep to the rules: your review covers only questions that have resolved.

## Settings you might change

Everything adjustable is in `bot_config.toml`, with notes beside each setting:

- **The panel**: which models forecast. If Metaculus grants free credits, try
  a stronger model such as Claude Opus.
- **Research sources**.
- **Limits**: how much one run may spend, and how many questions it takes.
- **Prices**: what each model costs, so the bot can count its spending. Add a
  price for any model you add.

After any change, run **Pilot bot** in **check** mode.

## When the next season starts

Metaculus updates the template for each season. When they do, a banner on
your fork's main page says it's behind: click **Sync fork → Update branch**,
then run **check** mode. The pilot files don't clash with the template's
files.

## Good to know

- **GitHub pauses scheduled runs** in a public repository after 60 days
  without any change to it. Make a small edit (to this guide, say) every month
  or so, and if GitHub emails you that the workflow was disabled, re-enable it
  in the **Actions** tab.
- **One alert per fault**: the bot remembers what it has alerted about, so a
  question that keeps failing sends one email, and it stops trying after 3
  attempts.
- **Help**: the Metaculus Discord's "build a forecasting bot" channel, or
  `ben [at] metaculus [.com]`.

## For the technically curious

- `pilot_bot.py` builds on the template's `main.py`, so the template's prompts
  and question handling stay as Metaculus wrote them.
- Run the tests on your own computer with `uv run --with pytest pytest tests -q`.
  They fake every outside service, so they cost nothing.
- Modes: `check` tests the keys and models, `test_questions` uses the
  practice tournament, and `tournament` runs the live season plus MiniBench.
  
