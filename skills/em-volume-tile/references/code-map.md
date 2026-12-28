# Tiling capability map

- Generate patch bounds deterministically from shape, patch size, and overlap.
- Persist start, end, and valid bounds in a JSON or CSV manifest.
- Merge predictions only when every expected patch is present.
- Test large or irregular stacks and cross-block ID mapping before real use.
- Do not infer coordinates only from mutable filenames.
