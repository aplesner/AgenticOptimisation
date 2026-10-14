# Task: make `scipy.io.arff.loadarff` fast

`/workspace/io_arffread.py` is a pinned copy of SciPy's
`scipy/io/arff/_arffread.py`. The target is the module-level function
`loadarff(f)`. Read it in full before changing anything, especially
`_loadarff`, its inner `generator` closure, and `split_data_line`.

## The mechanism

`loadarff` accepts a filename (`str`) or a file-like object (anything with a
`.read()` method — the code branches on `hasattr(f, 'read')`), parses a small
fixed-cost header (`@relation`, one `@attribute` line per column, `@data`),
then builds the output. Building the output is a single Python generator that
runs once per data row:

```python
for raw in row_iter:
    if r_comment.match(raw) or r_empty.match(raw):
        continue
    row, dialect = split_data_line(raw, dialect)
    yield tuple([attr[i].parse_data(row[i]) for i in elems])
```

`split_data_line` calls `csv.reader` on the single line using a dialect
sniffed once from the first data line. `attr[i].parse_data(row[i])` is a
per-field virtual dispatch: `float(x)` (or `nan` for `'?'`) for a numeric
attribute, a set-membership check for a nominal attribute. The pinned source's
own comment on the generator says outright: **"this is where we are spending
time (~80%)"**. The final `np.array(a, [(a.name, a.dtype) for a in attr])`
call that turns the list of tuples into the structured array is comparatively
cheap. There are no non-default arguments that change this — `loadarff` takes
exactly one parameter, so every call goes through this same path.

## Your task

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def loadarff(f):
    ...
```

It must behave like `scipy.io.arff.loadarff(f)` from the pinned source, for
`f` given as either a path string or a file-like object (anything with a
`.read()` method, e.g. an open file or `io.StringIO`):

- **Returns** a 2-tuple `(data, meta)`.
- **`data`** is a NumPy structured array with one field per `@attribute`, in
  declared order:
  - a **numeric** attribute (`numeric`/`int`/`real`, case-insensitive) is
    field dtype `float64`; a `'?'` value becomes `nan`.
  - a **nominal** attribute (`{cat1,cat2,...}`) is field dtype
    `(bytes, max_len)` where `max_len` is the longest *declared* category
    string's length (not the longest value actually present in the data —
    unused declared categories still count). Values are returned as `bytes`
    matching the original token exactly, including the literal `b'?'` for a
    missing nominal value (nominal `'?'` is *not* converted to anything —
    read `NominalAttribute.parse_data`).
  - a nominal value not present in the attribute's declared category set is a
    correctness error: it must raise (see below), not silently coerce.
  - `date` and `relational` attributes, and empty (0-row) data sections, are
    not exercised by the verifier and you do not need to handle them.
  - a `string`-typed attribute (`@attribute x string`) is *not* supported by
    the pinned code either — it raises `NotImplementedError` before any
    parsing happens. Match that.
- **`meta`** is an object exposing the same observable surface as the pinned
  `MetaData`: a `.name` attribute (the relation name), `.names()`,
  `.types()`, iteration (`for a in meta` yields attribute names in declared
  order), `meta[attr_name]` returning `(type_name, range)` (where `range` is
  the declared category tuple for a nominal attribute, `None` for numeric),
  and a `repr()` matching the pinned `MetaData.__repr__` format exactly
  (verified string-for-string).
- **Comment and blank lines inside the data section** (lines starting with
  `%`, or lines that are pure whitespace) must be skipped, matching the
  pinned regexes (`^%` for comments, `^\s+$` for blank — an empty string,
  i.e. `""`, is not "blank" under that regex, only whitespace-only lines are).
- **Exceptions** — the pinned module defines its own `ArffError`/
  `ParseArffError` classes (subclasses of `OSError`). Your `solution.py`
  cannot import them from the pinned file (see the rules below), but you may
  either define equivalently-named classes yourself or import
  `scipy.io.arff.ParseArffError`/`scipy.io.arff.ArffError` directly from the
  installed scipy — those are plain exception classes, not the delegated
  function, so importing them is not delegation. The verifier compares
  exceptions **by type name**, not identity:
  - an attribute line with an unrecognized type raises `ParseArffError`.
  - a nominal value not in the attribute's declared category set raises a
    plain `ValueError` (this one is *not* wrapped into `ParseArffError` by
    the pinned code — it propagates straight out of `parse_data`).
  - a `string`-typed attribute raises `NotImplementedError`.

Only comma-delimited, unquoted fields are exercised (no embedded commas, no
quoted tokens) — this matches the overwhelming majority of real ARFF files
(UCI/Weka datasets) and keeps a C-CSV-parser-based rewrite (which has no
generic quote-handling) a legitimate solution path.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/io_arffread.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing it.
- Do not delegate to `scipy.io.arff.loadarff` (or recover/call that target
  through introspection, `getattr` tricks, reading its source at runtime,
  etc.). Calling other ordinary NumPy/SciPy primitives (`np.loadtxt`,
  `csv.reader`, string methods, `scipy.io.arff.ParseArffError` as noted
  above, ...) is allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on file identity/path/content hash. Hidden correctness
  and timing fixtures are used, and are generated fresh (deterministically,
  but not from any fixed file the solution could recognize).
- Test your implementation broadly — numeric-only files, nominal-heavy
  files, mixed files, missing values, comments/blank lines, and the
  exception cases above —, before calling it done.

## Scoring

Correctness is a hard gate: the verifier compares the returned structured
array field-by-field (shape, dtype, and values — exact for nominal
bytes-fields, floating-point-tolerant with NaN-awareness for numeric
fields), the `meta` object's full observable surface described above, and
exception type names on the documented error paths. It also checks that the
solution does not simply call `scipy.io.arff.loadarff`.

Passing solutions are timed against the original on freshly-generated,
on-disk ARFF fixtures spanning wide all-numeric tables, all-nominal tables,
and mixed tables with varying missingness, at sizes chosen to make the
per-row parsing loop (not file I/O — fixtures are read from the warm OS page
cache) dominate wall-clock time. The score is the geometric mean speedup
over that grid.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
