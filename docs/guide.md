# book2audio, in detail

The [README](../README.md) is the short version. This page holds the rest.

## Day to day

Copyright pages, tables of contents and the like are left unticked. The page tells you how long the audio is and about how long it will take to create with the chosen model.

Books are read one after the other, in the order of the list, chapters in order. The queue is saved on disk (`~/Audiobooks/.queue.json`) at every change. Under the list, the queue shows how long the books waiting should take, and while one is read, when the whole queue should be done. It gets more precise as the current book is read. No time is shown for a model whose speed on this Mac is not known yet.

**Several books at once.** Drop or choose several files together: each one gets a tab. Set up the first one and click **Create the audiobook**: the reading starts, and the next tab opens. Each other book joins the queue with its own **Add to the queue** click; **Close** leaves a book out. Your choices on a tab are kept while you look at another one.

**Listen in the page.** A finished book (or a failed one with chapters already read) has **Play the audiobook** in the queue. The player opens under the list: choose a chapter to go to it, and next time the book starts again where you stopped listening. Without a `.m4b` (WAV or MP3 output), the chapter files play one after the other. Safari and Chrome play the `.m4b`; if the browser cannot, open the book's folder.

**Order of the queue.** Drag a waiting book up or down the list, or use **Move up** and **Move down**. The book being read, and the finished ones, stay where they are; the next book read is the first one waiting.

The voice model downloads once, the first time you use it. After that, models are loaded from the copy on your Mac in `~/.cache/huggingface`, without contacting Hugging Face.

Audio files go to `~/Audiobooks/<book title>/`, from the page and from the command line alike (`-o` picks another folder). If another book with the same title is already there (two "Tome 1"), the new one goes to `~/Audiobooks/<book title> - <author>/`, and its audiobook file is named the same way, so neither replaces the other, in iCloud Drive either. A book already started always carries on in its own folder.

A book read again carries on only with the same voice. Each finished chapter is recorded with the model, voice, language and speed that made it (in the hidden file `.made-with.json` of the book's folder). If another voice or model is chosen, the page marks those chapters "other voice" and ticks them. When the reading starts with another voice, model or speed (`--speed`), the old chapters and their audiobook go to the Trash and the whole book is read again, so one audiobook never mixes two voices. To keep both versions, rename the book's folder first. Chapters made before this record existed are kept as they are.

While a book is being read, the page shows the percentage done and the time left, and the Mac is kept awake. Keep the lid open and the charger plugged in: nothing can keep a Mac awake with its lid closed. On battery, book2audio reminds you of this when the reading starts.

A finished chapter is turned into its audio file while the voice already reads the next one, so the voice never waits. At the end of each book, the log says where the time went (loading the voice, the voice itself, levelling, writing, encoding, the audiobook file), and the last readings' measures are kept in `~/Audiobooks/.timings.json`, by model: they show what is worth speeding up on this Mac.

When the whole queue is finished, a notification says how many books are ready and how many failed (only the books read since the queue was started; the last book's own notification is folded into it). A single book keeps its own notification. Notifications follow the language of the page, or of your Mac when no page has been opened.

**Pause** stops after the current passage. You can pause at any time, and a crash or a reboot loses nothing: the queue is kept, and the position inside the current chapter is saved after every passage.

If the reading is cut by something else (a crash, a power cut, a restart of the Mac), it carries on by itself where it stopped: at the next login, book2audio starts again in the background, without opening the page, as long as books are waiting. This login item is removed when the queue is finished, or when you press Pause or quit. If you open book2audio yourself after a crash, the reading also carries on at once.

A night is not lost to one odd sentence: a passage the voice cannot read is tried again, then sentence by sentence, and only what cannot be read is left out (the queue says how many passages). If the voice can read nothing three passages in a row, the book stops there, as failed, and the next one starts. Pocket TTS and Kyutai run in a process of their own: if it stops, it is started again; if it stops answering, it is stopped after a few minutes and started again.

A book that fails is marked as failed and the next one starts; its audiobook is still built with the chapters already read. The queue says in plain words what went wrong and what to do (out of memory, no internet for the first download of a model, a voice that would not start or kept getting stuck, a damaged or protected book file, ffmpeg missing). The technical detail appears when you hover over the failure, and is in the log: under Show details while it runs, and in `~/Library/Logs/book2audio.log`. The `.m4b` audiobook of a book is rebuilt at the end of each run with every chapter finished so far, and a good one is only ever replaced by a complete one. Its tags carry the series (as show, grouping "Name #2" and episode id, which Audiobookshelf and most players read), the volume number, the summary and the year of publication when the EPUB has them; Calibre's placeholders (series index 1.0 on every book, the unknown date 0101) are ignored. A PDF gives only its title and author. Before reading, book2audio checks that the disk has room for the book; a disk that fills up anyway is said plainly, and everything read so far is kept. If the copy to iCloud Drive fails, the book is still ready on this Mac, and the queue says so.

To remove it: `uv tool uninstall book2audio` and delete `~/Applications/book2audio.app`. Audio files stay in `~/Audiobooks`, models in `~/.cache/huggingface`.

At the top of the page, a green light shows that book2audio is on. The page follows your Mac's light or dark appearance. The circular arrow restarts book2audio, which is how you pick up a new version after an update: a book being read goes on where it stopped. The power button turns it off; to turn it on again, open it from your Applications folder and the page reconnects by itself. Starting it twice is harmless: the second time simply reopens the page.

## Languages and voices

The language is read from the book, and you can change it in the page. For each language, book2audio offers the models that speak it and fit your Mac.

| Model | Languages | Notes |
|---|---|---|
| Voxtral 4-bit (Mistral) | French, English, Spanish, German, Italian, Portuguese, Dutch, Hindi, Arabic | The default wherever it speaks the language. Natural, about 11x real time on an M6 with 32 GB. A full-size version is also offered: same voices, about half as fast |
| Kokoro | English, French, Spanish, Italian, Portuguese, Hindi, Japanese, Chinese | Small and fast. The default for Japanese and Chinese |
| Pocket TTS (Kyutai) | French, English, German, Spanish, Italian, Portuguese | Runs on the CPU, for Macs with little memory |
| Kyutai TTS 1.6B | French, English | Experimental: not confirmed on a real Mac yet |

### Choosing a voice

Each model comes with several voices: 2 in French and 5 in English for Voxtral, 6 for Pocket TTS in each of its languages, 24 in English for Kokoro. Under each voice, a line says whether it is a woman or a man, and its tone or accent. The page lists them all. Press play next to a voice to hear it say the same two sentences as the others, so only the voice differs.

A sample that has been published with the project plays at once, without loading a model. Any other sample is created on your Mac the first time you ask for it, then kept in `~/Audiobooks/.voices`. "Create all samples" loads the model once and makes every missing one.

### Your own voice (experimental)

Pick "Your own voice" in the model list to have a book read with a voice you record: yours, or the voice of someone who agrees. Read the short text shown in the page for about 15 seconds, or choose a recording you already have, give it a name and save it. The recording stays on your Mac, in `~/Audiobooks/.voices/mine`, and can be deleted from the page.

This uses Chatterbox (MIT licence), which imitates the voice in the recording and speaks 23 languages. A quiet room matters more than a long recording: the model listens to the first 10 seconds. It is never picked automatically. This part has not been run on a real Mac yet.

Only record a voice with the agreement of the person it belongs to.

To make every sample from the command line, in French and English, for each model that fits your Mac:

```bash
book2audio --voice-samples
```

French is the language tested most. English and the others use the same models and the same code, but have had less listening.

Pocket TTS and Kyutai TTS install themselves in a separate environment the first time you pick them. Voxtral 4-bit is a 2.5 GB download (8 GB for the full size) and its licence is non-commercial (CC BY-NC 4.0): fine for listening to your own books, not for selling audio.

**Compare models.** The "Compare models" button reads the same one-minute passage with each model and shows, for each, the audio to listen to and its measured speed on your Mac. From the terminal: `book2audio book.epub --compare`.

## Benchmark

French, measured on a MacBook Pro M6 with 32 GB: three chapters of a novel (31 minutes of audio), or two minutes for the full-size Voxtral.

| Model | Speed | Passages at a time | Runs on | Memory needed | Suits a Mac with |
|---|---|---|---|---|---|
| Voxtral 4-bit | 10.9x real time (2.8x one by one) | 16 | GPU | about 3.5 GB, and up to 1.3 GB for the passages | 8 GB if other apps are closed, 16 GB and up |
| Voxtral, full size | 5.9x (1x one by one) | 16 | GPU | about 9 GB, and up to 1.3 GB for the passages | 16 GB if other apps are closed, 24 GB and up |
| Pocket TTS | 5.3x | 1 | CPU | about 1.5 GB | 8 GB and up |
| Kokoro | 21.7x | 1 | GPU | about 1.5 GB | 8 GB and up |

2x real time means one hour of audio takes half an hour to create. "Memory needed" is an estimate.

### Several passages at a time

Voxtral reads up to 16 passages of a chapter together. They are written in the order of the book, and stopping and resuming work as before; a stop loses only the passages read ahead, about a minute of work on the M6, which are read again. The voice, the loudness and the pauses are the same; the intonation of a given sentence can differ, as it does between two readings one by one.

book2audio chooses how many by itself, at the start of each chapter, from the memory that is really available: 16, 8, 4, 2 or one by one, and never more than 4 on a Mac with 8 GB. It is made to stay off the disk, because a Mac that uses its disk as memory becomes many times slower:

- A tenth of the memory (at least 0.8 GB) is always left to macOS and the other apps. A passage that would take from it waits.
- The memory is checked about once a second. When it runs short, or when macOS starts writing memory to the disk, book2audio reads half as many passages at a time, down to one. If the disk was used, it stays there until the end of the book.
- When even one passage at a time is too much, it says so: quit other apps, or choose a lighter voice model.
- The memory the models have finished with is given back at once, instead of being kept in reserve (up to 5 GB before).

This cannot stop macOS from using the disk for other apps.

`--batch 4` sets the number by hand, and `--batch 1` reads one by one, as before. The other models read one passage at a time.

On a MacBook Pro M1 with 8 GB, the smallest Mac it was tried on, book2audio picks the model itself. These are first runs on one short chapter each, model loading included, so longer chapters should do a little better:

| Book | Model picked | Speed |
|---|---|---|
| French | Pocket TTS | 0.6x to 0.8x real time |
| English | Kokoro | 2.4x |
| French, Voxtral 4-bit chosen by hand | Voxtral 4-bit | 0.4x |

Below 1x, a book takes longer to create than to listen to: a 10 hour French book needs 13 to 17 hours on that Mac, so let it run overnight. It can be stopped and resumed. Kyutai TTS is not measured yet.

The M1 figures were measured one passage at a time. Reading by 4 has not been measured on that Mac: until it is, the estimate there promises no gain.

The page uses these speeds for its estimate under the chapters: the M1 figures on a Mac with 8 GB, the M6 figures above that, for the number of passages the free memory allows. They are counted on the text, 900 characters being one minute, so they can differ a little from the "real time" figures above. The listening time shown next to them is worked out separately, from what each voice really says in a minute in each language (about 1,040 characters in French with Voxtral, 1,165 with Pocket TTS): it changes when you pick another model or language. Every reading longer than two minutes, and every comparison, measures this Mac and moves its speed halfway towards the new figure, so one slow night does not spoil it (`~/Audiobooks/.reading-speeds.json`). When the book should take more than 10 hours, the page says so and, if no chapter is made yet, offers the best model that would finish it in one night, with its own time. It never switches by itself: the model it recommends reads better.

Run it on your own Mac:

```bash
book2audio --check    # your chip, your memory, and the models that suit them
book2audio --demo     # reads a short built-in text with each model, writes the audio and a BENCHMARK file
```

## How it reads

The book is read as written. A few things are said the way a narrator would say them, not the way they are printed:

- Abbreviations: "M." becomes "Monsieur", "Mme" becomes "Madame", "etc." becomes "et cetera".
- Roman numerals and ordinals: "Chapitre XII", "Louis XIV", "XIXe siècle", "1er", "3e".
- In French, a chapter titled only with a number ("8", "VIII", "Huit") is announced as "Chapitre huit": alone, the word is too short to be read well.
- Clock times: "7 h 12".
- Numbers with units and large numbers: "3 000", "25 %", "12 km", "1,5 kg", "10 000 €", "IIIe République", "Me", "vol.".
- Dialogue dashes are not pronounced, each new speaker gets the pause of a new paragraph, and a dash inside a sentence becomes a short breath.
- A scene break ("* * *", a rule, a blank line) becomes a longer silence, and the end of a chapter a longer one still.
- Footnotes are skipped: the number in the text and the note itself.
- A chapter's heading is not read again after its title, even when the table of contents words it a little differently. A title made up by book2audio ("Section 3", "Pages 12–45") is not read, and a part title with no text of its own ("Première partie") is said with the first chapter.
- Short chapters inside the book (a letter, a prologue) are kept. Pages outside the story (copyright, notes, index, "About the author", "Du même auteur"...) are left unticked on the page, and left out on the command line unless `--chapters` names them.
- The printed book's page numbers are skipped, and a sentence that a page cut in two is read in one go.
- Every passage is brought to the same loudness, so the voice does not drop from one passage to the next.

`--plain` turns all of this off.

## Names

Novels are full of invented or foreign names, and a voice guesses how to say them. Under a book, open **Pronunciation**:

- The names of the book are listed, most frequent first. A word counts as a name when it has a capital inside sentences at least three times, and is not mostly an ordinary word of the book. Up to 80 are shown; add any other name or word below the list.
- Press play to hear a name in a sentence of the book, with the chosen voice. This works when nothing else is being read.
- Write the name the way it sounds: "Loque" for "Locke". Enter saves it and plays it. Empty the box to go back to the name as written.

Only the voice changes. The correction is applied to each passage just before it is read; the text of the book, the names of the files and the chapter titles of the `.m4b` stay as they are. Whole words only: "Locke" does not touch "Lockes", but it does cover "Locke-là", "d'Erreth-Akbe" and "LOCKE". Capitals count: a correction for "Rose" leaves "une rose" alone. The longest name wins: "Locke Lamora" before "Locke". Without corrections, a book is read exactly as before.

**Kept with the book.** Corrections are saved at once in `.pronunciation.json`, a hidden file of the book's folder. When you open another book of the same series (or of the same author, since many ebooks do not name their series), the page offers the corrections made for the names it contains. Nothing is reused until you click **Reuse them**.

**A correction made when chapters are already read** never sends a book to the Trash:

- The finished chapters are kept. Those that say the name the old way are marked "old pronunciation", and stay unticked. **Read them again** ticks them; you can also tick only some.
- Only the ticked ones are read again. The old version of a chapter stays in place until the new one is ready, then goes to the Trash, and the `.m4b` is rebuilt.
- The chapters not read yet use the correction.
- A chapter stopped in the middle goes on where it was, unless the name was already read in it: then that chapter alone starts again.
- A book being read keeps the corrections it started with. The next time it starts, the new ones apply.

Choosing another voice still reads the whole book again, with the corrections.

In the terminal:

```bash
book2audio book.epub --names                      # the names of the book, and how they are said
book2audio book.epub --say "Locke=Loque" --say "Sabetha=Sabéta"   # corrects, then reads; "Locke=" goes back
book2audio book.epub --say-series                 # reuses the corrections of the other volumes
book2audio book.epub --say-again                  # also reads again the finished chapters concerned
```

Add `--names` to `--say` or `--say-series` to save the corrections without reading the book.

## PDF files

A PDF has no paragraphs and no chapters, only lines placed on pages. book2audio puts the book back together before reading it:

- **Chapters** come from the PDF's bookmarks. Without bookmarks, from its headings: lines in a larger type, or "Chapitre 3", "Chapter III", "Prologue"... Without either, the book is cut into parts of about twenty minutes, named after their pages.
- **Left out**: running heads, page numbers, footnotes and their numbers, and the table of contents page.
- **Paragraphs** are found from indents, short last lines and the space between lines. Words cut at the end of a line are joined again.
- **Language** is guessed from the text, since PDFs rarely carry it. `--lang` overrides it.
- **Cover**: the first page, when it holds little text.

A PDF made of scanned pages has no text: run it through OCR first (for example with `ocrmypdf`). Two-column layouts and pages full of tables are read less well than a novel.

## Command line

Everything the page does is also available in the terminal. If you cloned the repo instead of installing, replace `book2audio` with `uv run book2audio.py`, or double-click `Book2Audio.command`.

```bash
book2audio book.epub --list             # check the chapters
book2audio book.epub --preview          # 1-minute sample
book2audio book.epub --chapters 4-38 --iphone   # run it again to resume
book2audio book.pdf --list              # a PDF works the same way
```

Options: `--model kokoro|voxtral|voxtral-4bit|pocket|kyutai|<hugging face id>`, `--voice`, `--lang fr|en|en-gb`, `--speed 1.1`, `--format mp3`, `--no-titles`, `--no-m4b`, `--names`, `--say "Name=Sound"`, `--say-series`, `--say-again`, `--min-chars 500`, `-o <folder>`.

## Tests

`pip install pypdfium2 mobi beautifulsoup4 imageio-ffmpeg soundfile numpy pytest reportlab`, then `python -m pytest tests`. The tests read PDF and EPUB books made on the spot, so they run on any computer, without a Mac or a voice model. GitHub runs them on every push.

## How it works

One file, `book2audio.py`, in six steps: read the EPUB and its table of contents (or the PDF, its bookmarks and its layout), cut the text into sentences-sized passages, read each passage with the model through [mlx-audio](https://github.com/Blaizzy/mlx-audio), add short silences between sentences and paragraphs, encode each chapter with ffmpeg, then join the chapters into one `.m4b`.
