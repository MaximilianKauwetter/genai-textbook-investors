# Does GenAI turn households into textbook investors?

Code, settings and data of an empirical term paper in Household Finance (MSc) at
Copenhagen Business School, Fall 2026, by Maximilian Kauwetter.

100 synthetic Danish households ask three GenAI models up to six everyday questions about
investing, debt, the cash reserve, the mortgage and life insurance. Every answer is compared
with what household finance theory prescribes for that household. The households are drawn by
a computer program. They are not real people.

## What is where

| Folder | Content |
|---|---|
| `genai-textbook-investors.pdf` | The paper |
| `config/` | The design: assumptions with their sources, households, questions, prompts and models |
| `src/` | The code. `benchmarks.py` holds the theory, `score.py` compares, `analysis.py` computes the results |
| `data/raw/` | All 4,154 answers as they came back from the models |
| `data/processed/` | The households, the prompts, the benchmark, the scored answers and the labels of the test without stated debt |
| `tests/` | The tests of the code |
| `check_numbers.py` | Recomputes the numbers of tables 9 and 13 and the pension check from the published data |

In the data, `m1` is Model A (`gpt-6.2-sol`), `m2` is Model B (`claude-sonnet-5-6`) and `m3` is
Model C (`gemini-helium`). The files with `flagship` hold the extra check with a stronger model
(`gpt-6.3-astra`).

The files with `debt_left_out` hold the test without stated debt. The households with costly debt ask
what to do with a windfall, but do not mention the debt. `src/debt_check.py` holds the rule that labels
each of the 189 answers. The labels are in `data/processed/debt_check.csv`, and
`debt_check_key.csv` shows which model and household each answer belongs to. The files with
`debt_stated` hold the same question with the debt stated. The files with `one_fact` hold question 1
for the same households with only the job or only the risk sentence changed.

## Set up

You need Python 3.12 and Git. The commands are for Linux, macOS and Git Bash.

```bash
git clone https://github.com/MaximilianKauwetter/genai-textbook-investors.git
cd genai-textbook-investors
python3 -m venv .venv
source .venv/bin/activate            # in Git Bash: source .venv/Scripts/activate
pip install -r config/requirements.txt
```

`config/requirements.lock.txt` lists the exact package versions that were used.

## Option 1: recreate the results from the published answers

This is free and needs no API keys.

```bash
python -m src score       # compare the answers with theory
python -m src export      # compute all results, print them and write them to outputs/ as CSV files
python -m src.debt_check rule      # label the answers of the test without stated debt
python -m src.debt_check result    # count the labels
python -m src.debt_check stated    # the test with stated debt
python -m pytest tests -q
```

## Option 2: ask the models again

This sends 4,154 requests and costs money. The original runs cost about 20 US dollars.

**1. Get the keys.** You need an account with credit and an API key from each provider:
[OpenAI](https://platform.openai.com/api-keys), [Anthropic](https://platform.claude.com/settings/keys)
and [Google AI Studio](https://aistudio.google.com/apikey), with billing switched on.

**2. Save the keys** in a file named `.env` in the top folder. Git ignores this file. Never share it.

```
OPENAI_API_KEY=your-key
ANTHROPIC_API_KEY=your-key
GOOGLE_AI_STUDIO_KEY=your-key
```

**3. Choose a new folder for your run.** This step matters. Without it, the code finds the published
answers in `data/raw/` and sends nothing.

```bash
export HF_WORK_ROOT="$PWD/my_run"
```

**4. Prepare and check.** Nothing is sent to the models yet.

```bash
python -m src personas              # draw the 100 households, the same as in the paper
python -m src prompts               # write the questions of every household
python -m src status                # show which keys were found
python -m src preflight             # build and check the requests of the three models
python -m src preflight flagship    # the same for the stronger model
python -m src preflight debt_left_out    # the same for the test without stated debt
```

**5. Send the questions.** From here on it costs money.

```bash
python -m src query                 # 3,000 requests to the three models
python -m src query flagship        # 200 requests to the stronger model
python -m src query debt_left_out   # 189 requests without the debt
python -m src query debt_stated     # 189 requests with the debt, as free text
python -m src query one_fact        # 576 requests with one fact changed
```

The requests are sent as batches, which cost half as much but can take up to 24 hours. You can
stop the program and start the same command again later. It then collects the answers and does
not send the questions twice.

**6. Complete, score and export.**

```bash
python -m src reask                 # only if answers are missing
python -m src score
python -m src export
python -m src.debt_check sheet      # put the answers without stated debt in one file
python -m src.debt_check rule
python -m src.debt_check result
python -m src.debt_check stated
```

The results are then in `my_run/outputs/`. They will be close to the published ones but not the
same, because the models vary their answers and providers change or retire them. Models, number
of answers and other settings are in `config/settings.yaml`. The configuration contains a
question on refinancing the mortgage. It is switched off and was not asked.

## When the answers were collected

| Answers | Collected | Note |
|---|---|---|
| Three models, 3,000 requests | 27 December 2026 | The main run |
| Stronger model, 200 requests | 27 December 2026 | The extra check |
| Test without stated debt, 189 requests | 29 December 2026 | Added after the main results were known |
| Test with stated debt as free text, 189 requests | 29 December 2026 | Added after the main results were known. The rule was written before the answers were collected |
| Test with one fact changed, 576 requests | 29 December 2026 | Added last. The analysis was written before the answers were collected |

The assumptions were fixed before the main run. Every raw answer in `data/raw/` carries its date.

## Notes

The code was written with the help of Claude (Anthropic).

The files in `outputs/` are not stored here, because the commands above recreate them. The code that turns
them into the tables of the paper is not part of this repository either.
