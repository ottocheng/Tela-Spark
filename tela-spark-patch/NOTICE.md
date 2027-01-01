# Upstream notice — Tela

`engine-abi5-adaln-full.patch` in this folder modifies **Tela**
(<https://github.com/sfumato-ai/tela>, © Sfumato AI). This repository redistributes no Tela tree
and no Tela binaries — only the patch file, which quotes the lines it changes, and
`ENGINE_PATCHES.md`, which explains each one and quotes source in doing so.

## The patch follows Tela's licence, not MIT

The nodes, the installer and the tests are this project's own work and are published under the MIT
licence in the repository's [`LICENSE`](../LICENSE). The patch is different: it modifies Tela and
quotes its source, so it is a modification of Tela and is covered by Tela's licence. Applying it
produces a modified Tela, and that result stays under Tela's licence, not under MIT.

## Tela's own licence — read it

A copy of Tela's licence at the pinned `v0.5.1`, as upstream publishes it, is
[`TELA-LICENSE-v0.5.1.txt`](TELA-LICENSE-v0.5.1.txt): the *Sfumato Source-Available Community
License 1.0*. In outline — the licence text governs wherever this differs — it is free of charge
for an individual using it for personal, hobbyist or non-commercial purposes; for an accredited
academic or non-profit research institution using it strictly for non-commercial research or
education; and for a legal entity whose annual gross revenue and total cumulative external funding
are each strictly under USD 1,000,000. A legal entity at or above that threshold may not use Tela in
production or commercial operations without a paid commercial licence from Sfumato AI. Anything
redistributed under the licence must keep the licence file and the copyright notices, mark the
modifications, and stay under the licence.

The licence has changed between releases: releases later than `v0.5.1` state the *Business Source
License 1.1 (BUSL-1.1)*. **Check the `LICENSE` file in the upstream repository at the tag you
build or download** — the copy here is the one at `v0.5.1` and cannot keep itself current for you.

Model weights and LoRAs are not covered by any of this — MiniMax-H3, Qwen3-VL, the VAEs and any
community LoRA keep their own licences.
