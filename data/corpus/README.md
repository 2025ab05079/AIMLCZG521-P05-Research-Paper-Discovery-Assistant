# P05 research corpus — Member 2 (2025AB05039)

Eleven papers on dense retrieval, sentence embeddings, and RAG. Stable IDs
and verified paper titles, original URLs and SHA-256 checksums are in
`manifest.json`. All PDFs are unchanged copies from their original sources.

Paper02–Paper11 are ACL Anthology papers published after 2016, covered by the
[ACL copyright policy](https://aclanthology.org/faq/copyright/) and
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Authors are
credited in the original documents and manifest.

Paper01 (Lewis et al., arXiv:2005.11401v4) is available for local reading and
testing but has an arXiv non-exclusive distribution license rather than an
explicit redistribution license. It is deliberately ignored by Git.
Before running UC1/UC2 on the real corpus, download it directly:

```bash
python data/corpus/download_corpus.py
```

The download script verifies SHA-256 integrity and skips already verified files.
No live document crawling is performed by the assistant; ingestion operates
only on local PDFs. The full corpus is 11 documents after the setup step.
