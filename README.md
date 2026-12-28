<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
    <img src="assets/banner-light.png" alt="book2audio. Drop your book. Click once. Listen. Ebooks into audiobooks with a natural voice. Simple and free, on your Mac." width="100%">
  </picture>
</p>

book2audio turns an ebook or a PDF into an audiobook on your Mac. It detects the book's language and picks the most natural voice your Mac can run. Free and open source. Nothing leaves your Mac.

<p align="center"><img src="assets/demo.gif" alt="Dropping a book, clicking Create the audiobook, and the finished audiobook in the list" width="820"></p>
<p align="center"><sub>Demo with a test book, sped up. A real book takes from about a tenth of its listening time to longer than it, depending on your Mac.</sub></p>

> [!IMPORTANT]
> **This tool is intended for use with non-DRM, legally acquired eBooks only.**
> The authors are not responsible for any misuse of this software or any resulting legal consequences.
> Use this tool responsibly and in accordance with all applicable laws.

## Install

On a Mac with Apple Silicon (M1 or later), paste this in the Terminal:

```bash
curl -LsSf https://raw.githubusercontent.com/alexandre-darmon/book2audio/main/install.sh | sh
```

It takes a few minutes the first time, then opens book2audio in your browser. Run the same command again to update.

Next time, open **book2audio** from the Applications folder inside your home folder.

## Use

1. Drop your book: EPUB, AZW3, MOBI or PDF, without DRM. Several books at once open one tab each.
2. Keep the whole book, or untick chapters.
3. Click **Create the audiobook** and wait for the reading to end.

The audiobook is one `.m4b` file with chapters and the book's cover, in `~/Audiobooks`. The series, volume number, summary and year of an EPUB (or of an AZW3 or MOBI once converted) go into its tags, so audiobook players can group the volumes; a PDF gives only its title and author. Reading can be paused and resumed at any time. After a crash, a power cut or a restart, it carries on by itself where it stopped. Resuming keeps the chapters made with the same voice; choosing another voice, model or speed reads the whole book again and moves the old chapters to the Trash (rename the book's folder first to keep both).

## On your iPhone

Leave "Also send it to my iPhone (iCloud Drive)" ticked. The audiobook appears in the Files app, under iCloud Drive, Audiobooks. Open it in an audiobook player such as BookPlayer, which keeps your position.

## Good to know

- **Languages.** French and English are the ones tested. Nine others are offered: Spanish, German, Italian, Portuguese, Dutch, Hindi, Arabic, Japanese and Chinese.
- **Speed.** On a MacBook Pro M6 with 32 GB, a French book is created about 10 times faster than it is listened to: several passages are read at a time, as many as the free memory allows, without using the disk as memory. On a MacBook Pro M1 with 8 GB, it takes longer than listening: let it run overnight. The page shows how long the book should take on your Mac before it starts; when that is more than a night, it offers a faster model with its own time, in one click.
- **Voices.** Click "Change" to hear each voice and pick another one, or to record your own (experimental).
- **Names.** If the voice says a name badly, open **Pronunciation** before you start: the names of the book are listed, most frequent first. Hear each one, write it the way it sounds (Loque for Locke), and reuse your corrections in the other volumes of the series.
- **Interface.** In French when your browser is in French, in English otherwise.
- **Queue time.** Under the queue, how long the books waiting should take, and when the whole queue should be done.
- **Listen in the page.** A finished book has **Play the audiobook** in the queue: choose a chapter, and it starts again where you stopped listening.
- **When a book fails.** The queue says in plain words what went wrong and what to do; the next book starts meanwhile.
- **Notifications.** On the Mac, one when each book is done, and one at the end of the queue saying how many books are ready and how many failed, in the language of the page or of your Mac.
- **Licences.** The code is MIT. The default voice model, Voxtral, is for non-commercial use (CC BY-NC 4.0).

Voices, models, measured speeds, reading rules, PDF files and the command line are in the [guide](docs/guide.md). What comes next is in the [roadmap](ROADMAP.md).

## Limits

- Books bought on Amazon or Apple are DRM-protected and cannot be read.
- Chapters come from the book's table of contents, even when several chapters share one file. A book with no table of contents and everything in one file gives one long chapter.
- A PDF made of scanned pages has no text to read: run it through OCR first. See [PDF files](docs/guide.md#pdf-files) for how a PDF is read.
- Footnotes (the number in the text and the note itself), tables and the printed book's page numbers are skipped. So are pages outside the story: copyright, notes, index, "About the author"...

## Remove

`uv tool uninstall book2audio`, then delete `~/Applications/book2audio.app`. Your audiobooks stay in `~/Audiobooks`.
