# Can a computer read your signing without knowing it's you?

Sign language apps don't really need your whole video. They can turn you into a
bunch of dots (hands, body, face) and read the signs from those.

Sounds private, right? Well, not really. Those dots can still give away *who* you
are. So this project asks one simple thing:

**How few dots can you keep and still read the sign, without outing the signer?**

## What I found so far

| What you keep | Dots | Gets the sign right | Guesses who's signing |
|---|---:|---:|---:|
| Just the fingertips | 10 | 94% | 18% |
| One hand | 21 | 96% | 20% |
| Both hands | 42 | 94% | 22% |
| Hands + upper body | 62 | 93% | **77%** |
| Everything, face included | 543 | 82% | **99%** |

There are 10 signers, so a blind guess gets 10%. The "who's signing" column is the
best any of my five models could do. The sign column is my main model (a BiGRU) on
people it never saw before.

The short version:

* **Ten fingertips go a long way.** You still get about 94% of the signs.
* **The body and face are what give you away.** Hands alone barely do.
* **It looks like it's how you're built, not how you move.** I averaged all the motion out
  of each clip and a very basic model *still* knew who it was.
* **More dots isn't automatically better.** My main model does worse with all 543,
  because it starts memorizing instead of learning.

![Sign accuracy against signer accuracy for each group of dots](results/figures/tradeoff_curve_bigru.png)

Before you quote any of this, the fine print: it's one dataset with only ten people,
and every privacy number means "*at least* this much leaks". Somebody with a better
model could do better than mine. All the numbers are in [`RESULTS.md`](RESULTS.md),
and the stats are in [`ANALYSIS.md`](results/analysis/ANALYSIS.md).

## Try it

You'll need a Mac with Apple Silicon or a Linux machine (a GPU helps, a CPU works),
plus about 6 GB of free space. Install [`uv`](https://docs.astral.sh/uv/) first, and
`make setup` uses it to grab Python 3.11 and everything else.

```bash
git clone https://github.com/pokecedgo/SLR_CV_Research.git
cd SLR_CV_Research

make setup        # installs everything
make dashboard    # opens the dashboard at http://localhost:8501
```

My results are already in the repo, so you can poke around the dashboard right away.
(Watching a clip is the one thing that needs the videos downloaded first.)

Want to run the whole thing yourself? Here you go, in order:

```bash
make download       # gets the LSA64 videos (1.9 GB)
make metadata       # works out which sign and which signer each clip is
make extract        # turns videos into dots (about an hour, fine to stop and resume)
make grid           # the main experiment (about 2 h)
make baseline       # the ResNet-18 comparison (about 4 h)
make attack         # tries harder to spot the signer (about 2.5 h)
make linear-attack  # same idea with zero motion (about a minute)
make ablations      # what happens if I change the prep steps?
make ablations-std  # same, with rescaled inputs
make analysis       # stats
make plot           # figures
make results        # writes RESULTS.md
```

Once the videos are downloaded, `make all` does the main parts in one go (everything
except the attack, ablation and stats steps). Plain `make` lists every command. Those
times are from an M-series Mac and they're on the hopeful side, since
a real run takes longer. If a run dies halfway, what it finished is already saved.

> **Please don't upgrade `mediapipe`.** It's stuck on 0.10.21 on purpose. Newer
> versions dropped the one feature this whole project leans on. Same deal with
> Python: stick to 3.11.

## The videos

I'm using **LSA64**, a set of Argentinian Sign Language videos: 64 signs, 10 signers,
5 takes each, so 3,200 clips.

It's free for research and learning, but not for anything commercial, and you have to
credit the authors (license: CC BY-NC-SA 4.0). My notes on that are
[here](docs/LSA64_LICENSE_NOTES.md).

**The videos never leave your computer.** Neither do the dots made from them. Git
ignores that whole folder, so there's no footage of anyone in this repo.

Heads up: the "cut" download link on the dataset page actually gives you the raw
videos. So I grab the raw ones and trim the dead time myself.

## How it works

**1. Pick some dots.** There are 15 groups, from 2 wrists up to all 543. Some are
mine, and some are copied exactly from the dos Santos
[`islr-subset`](https://github.com/danielelvs/islr-subset) repo. They're all listed
in [`configs/subsets.yaml`](configs/subsets.yaml).

**2. Ask two questions.** *What's the sign?* and *who's signing?* Same dots, same
clips, same amount of training for every group, so the comparison is fair.

**3. Don't let it cheat.** This part matters a lot:

| Test | What the model has never seen |
|---|---|
| Read signs from new people | those signers, at all |
| Read signs from people it knows | those takes (this one's easier) |
| Guess who's signing | those *signs*, so it can't just memorize a clip |

A check runs before any training and stops everything if test clips sneak into the
training pile.

**4. Try hard to break the privacy.** One weak model failing to spot you proves
nothing. I learned that the hard way. My first model was only so-so at spotting people,
then a ResNet-18 looked at *the exact same dots* and nailed it. So now I try five models
and report the worst case.

The models are a small BiGRU (the main one), a bigger BiGRU, a transformer, a
ResNet-18 based on the dos Santos paper, and a plain linear one.

### Stuff I checked so you don't have to wonder

* **Does centering people on their shoulders hide who they are?** Nope. Turning it
  off changes the signer score by about 0.01.
* **Does signing speed give you away?** Not much. Also about 0.01.
* **Does rescaling the numbers matter?** Yes, a lot. It bumps signer guessing by
  about 0.20. That's why my main model looks more harmless than it should.

Those three ran on a smaller set of tests, so treat them as a good hint, not gospel.
More "but why?" answers are in the [FAQ](docs/FAQ.md).

## The dashboard

It runs on your own computer. No login, no hosting. Here's what's in it:

* **Rounds**: watch one experiment as an animated flow chart, then see its report
  card. A guide up top tells you what to do next.
* **Trade-off**: every round on one curve, with the sweet spot marked.
* **Sources**: the only papers the draft is allowed to cite.
* **Research paper**: a draft that grows as you lock in rounds. It looks like a real
  two-column paper, and you can edit it or save it as a PDF.
* **Glossary**: the nerdy words, in normal words.
* **Progress emails**: weekly updates ready to copy, pictures included. It never
  sends anything by itself.
* **More**: watch a clip as dots, see how much each group of dots gives away, and dig
  through every result.

There's a little version number in the bottom-right corner. If it turns orange, the
code changed since you opened it, so just restart the dashboard.

### Writing the paper with it

**Run a round.** *Quick check* takes about a minute and is just for a peek. *Full
round* does it properly, and only those can go in the paper. You can also do it from
the terminal: `make round SUBSET=fingertips_10 PRESET=quick`.

**Lock it in.** That adds the round to the paper, updates the parts it affects, and
goes looking for related papers. It won't write over anything you edited or
approved. Changed your mind? Unlock it.

**Check the papers it found.** It looks on Semantic Scholar, arXiv and the ACL
Anthology, and opens every link to make sure the paper is real before adding it. The
ones it isn't sure about wait for you, each with a short review. If you see a glowing
**"Strong fit for your paper"** sticker, start there: it's close to the research
question, it's peer reviewed, and the link works. You still have to actually read it.
No source for a claim? The draft says `[needs source]` instead of making one up.

**The AI part is optional.** Put an `ANTHROPIC_API_KEY` in a `.env` file (copy
`.env.example`) and it'll draft the text for you. No key? It uses plain templates and
everything else still works. You see a cost estimate first, and there's a monthly cap.

**What gets sent out:** scores, settings, paper titles and abstracts, and the
paragraphs you've edited or approved go to Anthropic. Basic search words and paper IDs
go to the paper sites. Videos, frames and dots never go anywhere, and the code blocks
it if something tries.

**Back up your draft!** It lives in `research/`, and git skips that folder because
this repo is public. So GitHub does *not* have a copy.

## Where's everything?

| Look here | For |
|---|---|
| [`RESULTS.md`](RESULTS.md) | all the numbers and figures |
| `results/` | the raw tables, figures and stats |
| `configs/` | every setting, so nothing's hidden in the code |
| [`docs/FAQ.md`](docs/FAQ.md) | why I did things this way |
| [`docs/GLOSSARY.md`](docs/GLOSSARY.md) | what the words mean |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | how the code fits together |
| [`docs/REPRODUCING.md`](docs/REPRODUCING.md) | how to get the exact same numbers |
| [`notebooks/colab.ipynb`](notebooks/colab.ipynb) | training on a free Colab GPU (upload the dots, not the videos) |

## Want to build on it?

* **Add a dataset:** write a small `DatasetAdapter`. I left starter files for WLASL,
  ASL Citizen and DGS Corpus in
  [`src/spt/datasets/stubs.py`](src/spt/datasets/stubs.py).
* **Use a different body tracker:** write a `PoseEstimator`. If it can't see a dot,
  save it as missing (`NaN`), never as zero. Zero means "right between the shoulders",
  so a lost hand would look like it's sitting on your chest.
* **Don't shuffle the dot order.** It goes face, left hand, body, right hand. Change
  it and every group quietly breaks.

Run `make test` before you trust your changes.

## Credit where it's due

The videos come from Ronchetti and friends. If you use them, cite them:

```bibtex
@Article{Ronchetti2016,
  author  = {Ronchetti, Franco and Quiroga, Facundo and Estrebou, Cesar
             and Lanzarini, Laura and Rosete, Alejandro},
  title   = {LSA64: A Dataset of Argentinian Sign Language},
  journal = {XX II Congreso Argentino de Ciencias de la Computaci\'on (CACIC)},
  year    = {2016}
}
```

Several dot groups come from `danielelvs/islr-subset` (MIT). Its license is in
`tests/reference/islr-subset-LICENSE`.
