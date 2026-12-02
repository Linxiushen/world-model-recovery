# DINO-WM attention device portability contribution

Status: local review package. No upstream PR or message has been sent, and no
maintainer acceptance or merge is implied.

Suggested title: **Keep attention masks device-portable with a nonpersistent buffer**

The patch is generated from the real tracked `models/vit.py` at
`gaoyuezhou/dino_wm` revision `0a9492fa12044b852ae9e001cc74604b79c8bb0c`.
It replaces the constructor's hardcoded CUDA tensor with a nonpersistent
registered buffer. Attention math, frame-level causality and learned parameters
are unchanged. The patch also adds four CPU-only regression tests.

Files:

- `0001-register-attention-mask-buffer.patch`: apply-ready upstream diff.
- `test_attention_device_portability.py`: readable copy of the test added by the patch.
- `PR_BODY.md`: concise proposed English PR description.
- `verification.json` and logs: local pristine-source failure and patched-source verification.
- `OPTIONAL_SDPA.md`: separate optimization evidence, excluded from this patch.
- `UPSTREAM_LICENSE.txt`: upstream MIT license notice for the included source diff.

Apply from a clean checkout of the pinned upstream revision:

```bash
# Expected to fail on the unpatched CPU-only checkout:
python -m unittest discover -s /path/to/contribution-package -p test_attention_device_portability.py -v

git apply --check /path/to/0001-register-attention-mask-buffer.patch
git apply /path/to/0001-register-attention-mask-buffer.patch
python -m unittest discover -s tests -p test_attention_device_portability.py -v
```

Only PyTorch and einops are needed. The tests use a tiny randomly initialized
predictor. CPU forward/backward and causality run on CPU; a `.to("meta")` check
verifies movement to a different device without accelerator hardware. This is
not a CUDA or MPS execution test.

The local verification used temporary clones of the already cached pinned
repository, without network access or changes to the cached official source.
The baseline tests are run from outside the pristine checkout; the same tests
are then included in the patch and run after `git apply --check` and `git apply`.

Full-module pickle checkpoints made before this patch keep their serialized
plain tensor attributes when loaded. Registering a buffer in the constructor
does not retroactively migrate them. State-dict key compatibility is tested;
legacy full-object checkpoint migration is deliberately a separate concern.

Before submission, verify the maintainer's current contribution policy and
compare against the then-current upstream branch. This package verifies the
pinned revision, not an uninspected latest revision.
