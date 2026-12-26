# Upstream notice — Tela

`engine-abi5-adaln-full.patch` in this folder modifies **Tela**
(<https://github.com/sfumato-ai/tela>, © Sfumato AI). This repository redistributes **no Tela
source and no Tela binaries** — only the patch file that marks the changes, and
`ENGINE_PATCHES.md` explains each one.

## The patch follows Tela's licence, not MIT

The nodes, the installer and the tests are this project's own work and are published under the MIT
licence in the repository's [`LICENSE`](../LICENSE). The patch is different: it modifies Tela and
quotes its source, so it is a modification of Tela and is covered by Tela's licence. For the pinned
`v0.5.1` that licence permits use, modification and redistribution for non-commercial purposes only,
and requires redistributed modifications to stay under it. Commercial use of the patch, or of a
runtime built from it, needs a commercial licence from Sfumato AI.

## Tela's own licence is not MIT — read it

Tela ships under its own licence, and it has changed between releases: the pinned `v0.5.1` tree
states the *Sfumato Source-Available Community License 1.0*, while later releases state the
*Business Source License 1.1 (BUSL-1.1)*. **Check the `LICENSE` file in the upstream repository at
the tag you build or download** — this repository does not reproduce it and cannot keep it
current for you.

Applying the patch produces a modified Tela, and that result stays under Tela's licence, not
under MIT. If you redistribute or deploy a runtime built from it, follow Tela's terms and keep
upstream's licence and copyright notices with it.

Model weights and LoRAs are not covered by any of this — MiniMax-H3, Qwen3-VL, the VAEs and any
community LoRA keep their own licences.
