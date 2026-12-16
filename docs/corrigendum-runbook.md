# Corrigendum runbook — what is left, in order

Companion to [`corrigendum-combined.md`](corrigendum-combined.md) (the letter) and
[`corrigendum-2026-07.md`](corrigendum-2026-07.md) (the technical account). This file is the
operational checklist: what is done, what remains, who does it, and the exact click or command.
Publisher correspondence recorded through 2026-10-31.

## Done

| Item | Evidence |
|---|---|
| STAC 4.0.0 released | https://github.com/iLevyTate/stac/releases/tag/4.0.0 (2026-09-06) |
| Zenodo 4.0.0 deposit | https://doi.org/10.5281/zenodo.22554655; concept DOI 10.5281/zenodo.14545340 resolves to it |
| DOI metadata corrected | `CITATION.cff` and README badge carry the concept DOI; 18023657 listed as the 3.0.0-beta version DOI; `.zenodo.json` declares `isVersionOf` the concept DOI |
| Two drafts merged into one letter | `docs/corrigendum-combined.md`; the two source drafts carry a superseded notice |
| Reference-list section reconciled | Tate (2025a) → 4.0.0 DOI; Tate (2025b) keeps 15867066 (confirmed to be the 2.0.0.3 record); Tate (2024c) → 14053202; Ostrau et al. (2022) withdrawn on 2026-09-14: the typeset chapter carries the entry on printed p. 142. The 4.0.0 deposit's author of record is "Kennedy, Ben" (DataCite), not "Tate, L."; the cover note now says so and offers the editor the Kennedy, B. (2026) form. |
| Signature | Ben Kennedy, Capitol Technology University, matching the chapter byline |
| Reproduction | `python scripts/verify_v1_corrigendum.py` on `main` reproduces every figure the letter quotes (log in `corrigendum-2026-07.md`) |
| CI | green on `main` at fabab59 (run 54); the same steps re-run locally on 397c058: 63 passed, 3 skipped |
| Colab notebook | §3–§9 run on CPU 2026-09-07; two defects it surfaced are fixed (see step 5) |
| Quoted passages | all five Part I passages and the Appendix B tables match the submitted manuscript verbatim |
| Appendix B PDF | rendered from SCAN-Resources `Forms/Appendix-B-Scoring-v2.0.md` (`main`, ae7c7d0) with headless Chromium on 2026-09-09, 8 pages, metadata guard 0 hits, delivered as a file (not committed: the repository's PDFs are the published 1.0.0 record). It is not attached to the draft; attach it at send. |
| Send copy | The Gmail draft could not be used: Gmail rewrites every URL in a stored draft into a `google.com/url?q=` redirect, and did so again after a clean re-save. The draft was retitled "DO NOT SEND FROM GMAIL" and the letter was sent instead from a plain-text copy pasted into a new message from the university account. That copy is recorded as `corrigendum-sent-2026-09-13.md`. |
| IGI outcome | Accepted 2026-10-01; confirmed 2026-10-06: both chapters, DOIs unchanged, correction notice on the website and in the chapters, about eight weeks. Notice live on the [Aligned Minds chapter page](https://www.igi-global.com/chapter/aligned-minds-efficient-machines/395140), dated 2026-12-03; not yet shown on the [Beyond Intelligence chapter page](https://www.igi-global.com/chapter/beyond-intelligence/380428) as of 2026-12-16. Step 13. |
| Springer outcome | Vendor refused 2026-09-28; rerouted through the SEET 2025 volume editor 2026-10-01; proof reviewed and conditionally approved 2026-10-31. Final PDF and linked erratum still need verification. Step 14. |
| Branch housekeeping | Not done: origin still carries six branches besides `main` and the current working branch. `claude/stac-doi-metadata-wbiwdd` held one stranded commit (17ab08d, the full Tate (2025a) form in the two superseded drafts), cherry-picked on 2026-09-09; `claude/stac-doi-metadata-yw5zvv` is an older superset that `main` has overtaken; `docs/readme-rewrite` is PR #25, closed unmerged on 2026-09-09; the other three are fully merged. All six can be deleted. |

## Remaining, in dependency order

### 1. Cut SCAN-Resources 2.0.0 — done 2026-09-07

Released from commit 2155c39 (after PR #5 merged) as
https://github.com/iLevyTate/SCAN-Resources/releases/tag/2.0.0; Zenodo minted version DOI
10.5281/zenodo.22598618 the same day. Because PR #5 was in the tree, the deposit carries
instrument 2.0.0 (Sections A and D reworded) alongside scoring model 2.0.0, and the GitHub
release notes, extracted from the changelog's scoring-model section, omit the instrument
rework. The SCAN-Resources changelog now records what actually shipped; the release notes on
GitHub can be edited by hand to match (Releases → 2.0.0 → edit) but nothing depends on it.

### 2. Fill the SCAN-Resources DOI everywhere — done 2026-09-07

Version DOI 10.5281/zenodo.22598618 is in `docs/corrigendum-combined.md` (Part II and Part
III), the Gmail draft, SCAN-Resources `CITATION.cff` and README. The letter gained one sentence
noting the instrument 2.0.0 rework in the deposit. Every DOI in both trees resolves.

### 3. Confirm the recipients — done 2026-09-09

The draft goes to `bookproofing@igi-global.com`, cc `cust@igi-global.com` and the volume editor
`ZianShah.Kabir@uts.edu.au`. All three come from this chapter's own production trail in the
university mailbox: the proofing desk sent the typeset-proof notice for this book on
2025-11-14, the submission system sent the chapter approval on 2025-10-24 with Dr. Kabir in
copy and `cust@` as the support address. Nothing to change.

### 4. Typeset check — done 2026-09-14

Closed by the publisher itself. The proofing desk supplied the published chapter PDF on
2026-09-14 when it asked for the corrections as in-document comments, so the typeset text was
read directly rather than inferred from Crossref. Three findings, all in
[`corrigendum-marked-copy-2026-09-14.md`](corrigendum-marked-copy-2026-09-14.md):

1. Ostrau et al. (2022) is in the published reference list on printed p. 142. Item withdrawn.
2. Three of the five Part I quotations were reworded in copy-editing. The Abstract's strongest
   claim, that the hybrid was fine-tuned "for sparse, event-driven learning", was already removed
   in production; the printed sentence needs one verb changed.
3. Two locations need correction that no manuscript-based draft covered, on printed pp. 118 and
   134.

The Appendix B corrections and the two reference-list defects were all confirmed present in the
typeset chapter, unchanged from the manuscript.

### 5. Colab — done 2026-09-07 (CPU)

Every section of `notebooks/stac_v2_colab.ipynb` was executed cell by cell on CPU against
`main`; the numbers are in the verification log in `corrigendum-2026-07.md`. The run found two
things an editor would have seen and both are fixed: §3 reported one failed test (an absolute
coherence bar that the unconverted base model also fails; now a parity test), and §7 logged a
warning that RoPE is dropped directly above a result proving it is applied. A GPU run of §8 at
the notebook's default settings is optional; the CPU probe already shows the perplexity
recovery (18,468 → 1,137 in 50 steps).

### 6. Send - done 2026-09-13

Sent from `bkennedy1@captechu.edu` to `bookproofing@igi-global.com`, copying
`ZianShah.Kabir@uts.edu.au` and `cust@igi-global.com`, subject "Correction request - chapter DOI
10.4018/979-8-3373-5702-7.ch005", with `Appendix-B-Scoring-v2.0.pdf` attached. The attachment was
re-rendered in Times New Roman (Tinos, the metric-compatible substitute available on the build
host) with all dashes removed; 7 pages, identifying-metadata guard clean. The body as sent is
`corrigendum-sent-2026-09-13.md`.

### 7. Record it - done 2026-09-14

The send is recorded in the *Submission* section of `corrigendum-2026-07.md`, in row 6 of the
pre-send table in `corrigendum-combined.md`, and in `CHANGELOG.md`.

### 8. Human reply — received 2026-09-14

The auto-reply's warning about the loosely monitored inbox did not bite. A member of the proofing
team replied the next day asking for the corrections as comments in the digital copy rather than
as prose, and attaching the published chapter PDF. Two things in that reply set expectations:

> We can only guarantee the revisions for the digital copy of the publication if the revisions are
> accepted. If the revisions exceed our limitations, they may be forwarded to the editorial
> managers for further review in order to grant a correction erratum to your manuscript.

So the print edition is out of reach, the digital corrections are not automatic, and an erratum is
the escalation path rather than the default. The escalation routes from the earlier draft of this
step are held in reserve and are not needed unless the marked copy goes unanswered:

1. Reply directly to Dr. Kabir, since a volume editor can route a post-publication correction
   internally.
2. Add a note against this chapter in IGI's proofing system:
   `https://www.igi-global.com/submission/proofing/document/?did=152536` (login required).
3. IGI Global's editorial contact form at `www.igi-global.com/contact/`, citing the chapter DOI.

### 9. Marked copy returned — sent 2026-09-21

`Aligned-Minds-Efficient-Machines-CORRECTIONS-MARKED.pdf` was built from the publisher's own file
and delivered as a session file. **Sent 2026-09-21** as a reply on the original thread, with the
Appendix B 2.0 PDF re-rendered from the 2.1.0 tree, to `bookproofing@igi-global.com`, copying
Dr. Kabir and `cust@igi-global.com`. Final build 2026-09-20: 32 comments, after SCAN-Resources 2.1.0 (DOI 10.5281/zenodo.22865240)
was released; group B carries the seven reference defects from `reference-audit-2026-09-17.md`
and comment 26 the 2.1.0 Section A wording (see the marked-copy record). Reply to the same thread with it attached. Two points worth
making in the covering message: the Group 1 and Group 3 comments are small edits well inside the
digital-copy limits, while Group 2 replaces Appendix B wholesale and is the part most likely to
need the editorial managers, so an erratum for that group alone is an acceptable outcome. The
corrected Appendix B PDF was already attached to the 2026-09-13 message and does not need
resending unless they ask.

If the answer is that some corrections exceed the limits, the fallback is the erratum route they
named. The one thing not to accept quietly is Group 2 going uncorrected with no erratum, since a
reader following the published Appendix B assigns inverted profiles.

## Copies in circulation (tell them once the letter goes)

- James Tankard (jtankard@captechu.edu) received the full exegesis and all three chapters
  as one attachment on 2026-05-14 for a design-science dissertation built on the SCAN
  architecture. He holds the uncorrected STAC V1 account and the uncorrected Appendix B.
- The researcher outreach script on Drive (`SCAN_Researcher_Outreach_Campaign.md`,
  2026-06-07) describes STAC V1 as "a hybrid fine-tuned SNN-transformer with learnable AdEx
  neurons, surrogate gradients, and L1 spike regularization" and SCANAQ as "drawn from eight
  validated scales". If the campaign ran, those messages went out; the script needs the same
  rewording before any further use.
- No other outbound mail with the chapters attached was found in the gmail.com account.
- An unpublished draft on Drive, "SCANAQ and SCANUE: Bridging Psychometrics and AI for
  Personalized Cognitive Augmentation" (Kennedy, Mohammad, Wyandt; last edited 2025-04-19),
  cites "SCANAQ's scoring rubric (Tate et al., 2024a)" and walks a worked example through
  it. No venue, acceptance mail, or DOI for it was found; the exegesis lists three
  publications, not four. If it is ever submitted, the rubric reference and the worked
  example must move to scoring model 2.0.0 first.

## Not blocking

- [PR #5](https://github.com/iLevyTate/SCAN-Resources/pull/5) merged before the release rather
  than after, so there is no separate instrument-2.0.0 release to cut. Nothing further needed.
- The other IGI chapter, "Beyond Intelligence: The Synthetic Cognitive Augmentation Network
  Using Experts" (*Ensuring Secure and Ethical STM Research in the AI Era*), checked
  2026-09-09 from the Drive manuscript (41 pages). It has no appendices and no scoring tables;
  the SCANAQ appears only as an upcoming instrument, and STAC only as future work with no
  mechanism claim. Its four Zenodo references (Tate 2024a–d: 14052759, 14510407, 14053203,
  14545341) all resolve. No correction needed.
- The Springer chapter, "Synthetic Cognitive Augmentation Network" (Kennedy, Mohammad,
  Wyandt; *SEET 2025*, CCIS 2725, pp. 179–188, DOI 10.1007/978-3-032-08977-9_13, online
  2026-01-02), checked 2026-09-09 against the SEET submission manuscript on Drive and the
  Crossref reference deposit. STAC appears only as a future component and a pipeline diagram
  (Fig. 1), with no mechanism or result claim; there is no scoring appendix. Its three Zenodo
  references (SCANUE 14052759, SCAN-Resources 14053203, SCAN 14052885, all 1.0.0-alpha) resolve
  through DataCite to the right records. One sentence in §2.2 of the manuscript, "Although
  SCANAQ has not yet been implemented, it has been validated through current research,"
  overstates the instrument's status (see SCAN-Resources `PROVENANCE.md`); it is a soft claim
  with no dependent result, and the galley was not re-read for it. No correction letter to
  Springer is warranted. The galley proof (`643787_1_En_13_Chapter_Author.pdf`, 2025-11-11)
  sits in the university mailbox if a verbatim check is ever wanted.

## Needs its own amendment

- The PhD exegesis (June 2026) restates the STAC V1 feasibility claim in four places,
  reproduces the chapter's Appendix B in full, and carries two reference-list defects of its
  own, one of which (the SCAN 1.0.0-alpha entry pointing at the stac 2.0.0.3 DOI) does not
  occur in any chapter. The passages and the proposed wording are in
  [`exegesis-corrections.md`](exegesis-corrections.md). Route: the university's dissertation
  office. Dr. Wyandt's university address auto-replied on 2026-09-26 that he is no longer
  employed at Capitol and that dissertation inquiries go to the Director of Graduate School
  Operations, so the addendum goes to that office, not to his. He remains reachable at his
  personal address for the co-author side. This is independent of the IGI send and does not
  block it; with IGI's acceptance (step 13) the addendum can cite the forthcoming correction
  notices.
- The ecosystem site (scanerad.com) carried a "3-4× less energy" claim, an estimated
  performance chart with no source, a "validated" label on SCANAQ, and paper cards that
  omitted the Springer chapter and pointed two cards at the same IGI chapter. Corrected on
  2026-09-09 and deployed through ScanEcosystem PR #9. The tone reframing that followed is
  [ScanEcosystem PR #10](https://github.com/iLevyTate/ScanEcosystem/pull/10), merged
  2026-09-20 and deployed to `gh-pages` the same day (7a7fd8a); the live site was checked
  after deploy. The record commits in this repository are
  [stac PR #27](https://github.com/iLevyTate/stac/pull/27) and
  [stac PR #29](https://github.com/iLevyTate/stac/pull/29).

### 14. Springer: refused at the vendor, rerouted through the volume editor — 2026-09-28 to 10-06

Straive's production supervisor answered the 2026-09-26 request on 2026-09-28: "your correction
request could not be processed because your paper has already been published. All corrections must
be provided and finalized during the revision stage of publication. No belated corrections are
permitted after publication." That is the proof desk's answer to a proof question. A Correction
notice is a separate publication and is not something a production vendor issues.

Ben wrote on 2026-10-01 to the SEET 2025 volume editor, Dr. Muhammad Abdul Basit Ur Rahim
(California State University, Long Beach), and the conference address, restating the three items
and asking for the request to reach the CCIS publishing editor. The co-authors were copied. The
editor forwarded it to Springer's Production Manager on 2026-10-02 and wrote on 2026-10-06:
"Springer will send you updated PDF for proofread next week." Ben answered the same day that he
will return it within 48 hours of receipt.

**2026-10-19.** Abdul Basit reported that the volume had been published the previous week.
On SpringerLink, references 4 and 9 were unchanged and no Correction notice was visible.
The paywall prevented Ben from checking Section 2.2. Ben reported the missing corrections
and asked what would happen next. Abdul Basit said he would contact Springer again.

**2026-10-27.** In the revised text, reference 4 contained the corrected publication details
and Section 2.2 contained the corrected SCANAQ wording. Reference 9 on printed page 187
still ended in “(2021).” Ben requested its removal. Spikformer appeared at ICLR 2023,
and its arXiv preprint (2209.15425) dates to 2022. Ben also requested confirmation that a
public Correction notice linked to the chapter would cover all three changes. At this point
he was waiting for a revised PDF and had withheld final approval.

**2026-10-31.** The new proof removed “(2021)” from reference 9. Reference 4 had the
correct journal details but omitted its fourth author, Lee, G.P. Section 2.2 correctly
said that SCANAQ “draws on validated source scales.” Ben gave conditional approval and
asked Springer to add Lee and revise the opening note to identify both references and
Section 2.2. The erratum DOI did not resolve when checked that day.

**Next verification.** Check the final PDF for Lee and the revised opening note. Confirm
that the published erratum covers all three corrections and that its
[DOI](https://doi.org/10.1007/978-3-032-08977-9_49) resolves.


### 13. IGI accepted — 2026-10-01 and 2026-10-06

The Editorial Management Team answered the appeal on the appeal thread, five days after it went:

- 2026-10-01: "We have reviewed your concerns and will allow the revisions to be implemented.
  Please understand that we can only quarantine the digital copy on our database will be updated.
  The estimated time will be eight weeks because all files have been archived, and there is a
  process for us to retrieve them."
- Ben replied the same day with four questions (both chapters covered? same DOI and a visible
  correction note? work from the marked PDFs? who to contact?) and re-attached the three files:
  both marked copies and the Appendix B 2.0 PDF.
- 2026-10-06: "The after-publication team has all the information necessary, and they have begun
  the process of requesting both publications to be taken from our archives for editing purposes.
  The DOI for each chapter will not change, and a correction notice will be on the website and in
  the chapters. Our Proofing Coordinator overseas the after-publication processes and all
  correspondence can continue through this email."

So: both chapters, same DOIs, digital copies revised from the marked PDFs, a correction notice on
the chapter pages and inside the chapters, eight weeks from 2026-10-01 (late November 2026),
correspondence through the proofing desk address. Print copies keep the original text; the notice
is what tells a print reader. Ben acknowledged on 2026-10-07. The COPE-complaint fallback in the
appeal draft is not needed. Nothing is due from the author until IGI sends something to check;
when the revised files or the notice text arrive, verify every one of the 32 and 8 items against
them, and in particular that Appendix A carries the 2.1.0 Section A wording and Appendix B the 2.0
scoring model, before approving.

**2026-12-16.** The [Aligned Minds chapter page](https://www.igi-global.com/chapter/aligned-minds-efficient-machines/395140) (ch005) shows "A correction to this
manuscript has been published", dated December 3, 2026, and now lists pages 113–154. The
[Beyond Intelligence chapter page](https://www.igi-global.com/chapter/beyond-intelligence/380428) (ch007) shows no notice yet and still lists pages
257–286. Next: read both corrected chapters through the author account and verify the items
above.

### 12. Co-author agreement, and the two remaining letters — 2026-09-26

Ben put both remaining requests to Atif Mohammad and Matthew Wyandt on 2026-09-25 (subject
"Reference corrections on our IGI and Springer SCAN chapters: need your sign-off"). Both agreed on
2026-09-25 and 26. The two letters are drafted and were placed in Gmail on 2026-09-26 for transfer
to the university account:

- Springer: `springer-erratum-draft.md`, three items, to the Straive production contact with the
  co-authors in copy.
- IGI: `igi-editorial-appeal-draft.md`, one letter for both chapters, to the support address and the
  proofing desk with the ch005 volume editor, both ch007 volume editors, and the co-authors in
  copy, both marked PDFs and the Appendix B 2.0 PDF attached.

**Both sent 2026-09-26** from the university account (recorded here as 09-27 until the mail
headers were checked on 2026-10-08: the IGI appeal left at 17:21 and the Springer request at 17:32,
US Eastern), the Springer letter as a reply on the 2025-11-11 galley thread and the IGI appeal as
a new message on the ch005 thread. That closed every outbound item: three chapters, two
publishers, four letters. Editor and co-author addresses are kept in the mail threads, not in this
file. Outcomes are steps 13 and 14.

### 11. IGI refused at the proofing desk — 2026-09-21 to 23

Three replies from the Proofing Coordinator (Ms. DeannaJo Zombro) on the ch005 thread, covering
both chapters:

- 2026-09-21: both books "have been completed and in circulation for over three months, and we can
  no longer access the files for editing. Also, revising the bibliographical references after
  publication is not acceptable for reasons of ethical integrity."
- 2026-09-22: files are "temporarily archived for three months in the event contributors request
  additional revisions with probable cause. After three months, we no longer have access to editing
  the files."
- 2026-09-23: "there is no way to make any revisions to any files. Once the book has been published
  for three months, the files are locked for editing on all accounts."

Two things are wrong with this as a final answer. The proofing desk can only edit files; a
correction notice is a separate publication and does not need the files unlocked. And the ethics
claim is inverted: IGI signs its mail as a COPE member, and COPE's guidance is that errors in the
published record are corrected by a published notice, not left standing. The desk's own first
reply named the route: "forwarded to the editorial managers for further review in order to grant a
correction erratum". That is the next step, as a formal request to the editorial level rather than
the proofing level, with the volume editors and co-authors copied. Ben told Atif Mohammad and
Matthew Wyandt on 2026-09-25 that this is the plan; both acknowledged on 2026-09-25 and 26.

### 10. Beyond Intelligence (ch007) — sent 2026-09-21; Springer — see step 14

`Beyond-Intelligence-CORRECTIONS-MARKED.pdf` (eight reference comments, built 2026-09-17) **went
2026-09-21** as a new message to `bookproofing@igi-global.com`, copying `cust@igi-global.com`,
Atif Mohammad and Matthew Wyandt. Both IGI requests are now with the same desk on the same day.
The Springer erratum for the one "Spikeformers" entry is drafted after the two IGI emails are out.
