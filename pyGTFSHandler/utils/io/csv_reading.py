"""Reading GTFS csv files robustly."""
import os
import csv
import re
import warnings
from typing import Any, Dict, List, Tuple, Optional
import polars as pl
from tqdm import tqdm
from .. import gtfs_checker

from .gtfs_files import (
    ID_COLS,
    MANDATORY_COLS,
    search_file,
)


# ------------------------------
# DATE PARSER
# ------------------------------

def detect_csv_format(sample_text: str, max_lines: int = 1) -> Dict[str, Any]:
    """Guess the delimiter and quoting of a CSV from its first lines.

    Args:
        sample_text: The start of the file.
        max_lines: Lines looked at.

    Returns:
        ``{"delimiter", "quotechar", "doublequote"}``.
    """
    lines = sample_text.strip().splitlines()[:max_lines]
    sample = "\n".join(lines)
    try:
        sniffer = csv.Sniffer()
        dialect = sniffer.sniff(sample, delimiters=[',', ';', '\t', '|'])
        delimiter, quotechar, doublequote = dialect.delimiter, dialect.quotechar, dialect.doublequote
    except Exception:
        possible_delims = [',', ';', '\t', '|']
        delim_scores = {}
        for d in possible_delims:
            counts = [ln.count(d) for ln in lines if ln.strip()]
            if counts:
                variance = max(counts) - min(counts)
                delim_scores[d] = (sum(counts)/len(counts), variance)
        delimiter = min(delim_scores, key=lambda k: delim_scores[k][1]) if delim_scores else ','
        quote_candidates = ['"', "'"]
        qcounts = {q: sample.count(q) for q in quote_candidates}
        quotechar = max(qcounts, key=qcounts.get) if max(qcounts.values()) > 0 else '"'
        doublequote = (quotechar*2) in sample
    dot_nums = len(re.findall(r'\d+\.\d+', sample))
    comma_nums = len(re.findall(r'\d+,\d+', sample))
    float_point = '.' if dot_nums >= comma_nums else ','
    return {"delimiter": delimiter, "quotechar": quotechar, "doublequote": doublequote, "float_point": float_point}

# ------------------------------
# TRY PARSE SINGLE LINE
# ------------------------------

def try_parse_line(line: str, config: Dict[str, Any], expected_cols: int|None = None, header:list|None=None, schema:dict|None=None, mandatory_columns:list=[]) -> Tuple[List[str]|None, str|None, str|None, bool]:
    """Parse one CSV line, repairing the usual errors (stray quotes, missing or extra columns) and saying what was done.

    Args:
        line: The raw line.
        config: Format from :func:`detect_csv_format`.
        expected_cols: Number of columns expected.
        header: Column names.
        schema: ``{column: type}`` used to check values.
        mandatory_columns: Columns that must not be empty.

    Returns:
        ``(parsed values or None, error text, fix text, excluded flag)``.
    """
    line = line.strip()
    parsed = None
    error = ""
    fix = ""
    try:
        parsed = next(csv.reader([line], delimiter=config["delimiter"], quotechar=config["quotechar"], doublequote=config["doublequote"]))
    except Exception as e:
        fixed_line = re.sub(r'(?<=\w)"(?=\w)', "'", line)
        try:
            parsed = next(csv.reader([fixed_line], delimiter=config["delimiter"], quotechar=config["quotechar"], doublequote=config["doublequote"]))
            error += "Quotation error "
            fix += "Replaced embedded \" with ' "
        except Exception:
            return None, f"Quotation error: {e}", "excluded", True
        
    detected_cols = len(parsed)
    if expected_cols is not None and detected_cols != expected_cols:
        fixed_line = re.sub(r'(?<=\w)"(?=\w)', "'", line)
        try:
            parsed = next(csv.reader([fixed_line], delimiter=config["delimiter"], quotechar=config["quotechar"], doublequote=config["doublequote"]))
            if len(parsed) == expected_cols:
                error += f"Expected {expected_cols} cols, got {detected_cols} "
                fix += "Replaced embedded \" with ' "
        except Exception:
            error += f"Expected {expected_cols} cols, got {detected_cols} "
            fix += "Excluded "
            return None, error, fix, True
    
    if schema is not None and header is not None and parsed is not None:
        if len(header) != len(parsed):
            error += f"Len of parsed row {parsed} mismatch with len of header {header}. parsed: {parsed} header: {header}. "
            fix += "Excluded "
            return None, error, fix, True
        
        for col_idx, col_name in enumerate(header):
            if col_name not in schema:
                continue

            dtype = schema[col_name]

            val = parsed[col_idx]
            if val is not None:
                val = str(val).strip()

            original = val
            parsed_val = gtfs_checker.normalize_string(val,strict=False)

            # Skip empty values
            if val is None or val == '': 
                if col_name in mandatory_columns:
                    val = None 
                    original = None
                    if isinstance(dtype, str):
                        if "None" not in dtype:
                            error += f"None value in mandatory column {col_name} "
                            fix += "Excluded "
                            return None, error, fix, True
                else:
                    parsed[col_idx] = None
                    if isinstance(dtype, str):
                        if "None" not in dtype:
                            error += f"None value in column {col_name} "
                            fix += "Using default value. "
                            
                    continue
                
            try:
                if dtype == "date":
                    parsed_val = gtfs_checker.parse_date(parsed_val)
                elif dtype == "time":
                    parsed_val = gtfs_checker.parse_time(parsed_val)
                elif dtype == "time|None":
                    if parsed_val is None:
                        parsed_val = None 
                    else:
                        parsed_val = gtfs_checker.parse_time(parsed_val)
                elif dtype == "int|bool":
                    if parsed_val in ("true", "1"):
                        parsed_val = 1
                    elif parsed_val in ("false", "0"):
                        parsed_val = 0
                    else:
                        parsed_val = int(float(parsed_val))
                elif dtype == int:
                    parsed_val = int(float(parsed_val))
                elif dtype == float:
                    parsed_val = float(parsed_val)
                elif dtype == "route_type":
                    parsed_val = gtfs_checker.normalize_route_type(parsed_val)
                elif dtype == "exception_type":
                    if parsed_val == "added":
                        parsed_val = 1 
                    elif parsed_val == "removed":
                        parsed_val = 2 
        
                    parsed_val = int(float(parsed_val))
                    if parsed_val != 1 and parsed_val != 2:
                        parsed_val = None 
                        original = None
                        error += f"{parsed_val} not valid for {col_name}. Only [1,2] are valid. "
                        fix += f"Set {col_name} to None. "
                else:
                    parsed_val = parsed_val
            except Exception as e:
                error += f"Parse failed for column '{col_name}' value '{original}': {e} "
                if col_name in mandatory_columns:
                    fix += "Excluded "
                    return None, error, fix, True
                else:
                    parsed_val = None 
                    original = None
                    fix += f"Replaced {original} with None "

            # Track modifications
            if str(parsed_val) != str(original):
                error += f"Value in column '{col_name}' modified after parsing "
                fix += f"{original} -> {parsed_val} "

            # Apply modification directly to parsed list
            if parsed_val is None:
                parsed[col_idx] = None 
            else:
                parsed[col_idx] = str(parsed_val)


    if error == "":
        error = None 

    if fix == "":
        fix = None 

    return parsed, error, fix, False



def validate_and_load_csv(path: str, header: bool = True, csv_text=None):
    # Get schema info
    """Read a GTFS text file line by line, repairing or dropping bad lines, and report what was changed.

    Args:
        path: The file.
        header: The file has a header row.
        csv_text: The text, if already read.

    Returns:
        ``(parsed table, table of the errors found and fixes made)``, or None when the file cannot be found.

    Raises:
        Exception: If the file does not exist.
    """
    schema_dict, mandatory_cols = gtfs_checker.get_df_schema_dict(path)

    # Read CSV text if not provided
    if csv_text is None:
        if not os.path.isfile(path):
            raise Exception(f"File {path} does not exist")
        
        folder, file = os.path.split(path)
        path = search_file(folder,file)
        if path is None:
            return None
        
        with open(path, encoding="utf-8") as f:
            csv_text = f.read()

    lines = csv_text.splitlines()
    config = detect_csv_format(csv_text)

    expected_cols = None
    colum_names = None

    if header:
        header_line = lines[0].strip()
        lines = lines[1:]
        orig_colum_names, error_msg, fix, error = try_parse_line(header_line, config)
        if error or (orig_colum_names is None):
            raise Exception(f"Error parsing header of file {path}: {error_msg} {fix}")
        elif error_msg is not None:
            warnings.warn(f"Warning parsing header of file {path}: {error_msg} {fix}")
        else:
            error_msg = ""

        colum_names = []
        for i in orig_colum_names:
            new_col = gtfs_checker.normalize_string(i)
            if new_col != i:
                error_msg += f"Column name {i} changed to {new_col}"
            
            colum_names.append(new_col)

        if mandatory_cols is not None:
            for i in mandatory_cols:
                if i not in colum_names:
                    raise Exception(f"Column {i} not in file {path}")
            
        expected_cols = len(colum_names)
        header_error = error_msg 

    # Build initial Polars DataFrame with line content
    lines_df = pl.DataFrame({
        "line_number": range(1, len(lines) + 1),
        "content": lines
    })

    # Parse each line into structured columns
    lines_df = lines_df.with_columns(
        pl.col("content").map_elements(
            lambda line: {
                "parsed": try_parse_line(line, config, expected_cols, colum_names, schema_dict,mandatory_cols)[0],
                "error": try_parse_line(line, config, expected_cols, colum_names, schema_dict,mandatory_cols)[1],
                "fix": try_parse_line(line, config, expected_cols, colum_names, schema_dict,mandatory_cols)[2],
                "excluded": try_parse_line(line, config, expected_cols, colum_names, schema_dict,mandatory_cols)[3],
            },
            return_dtype=pl.Struct({
                "parsed": pl.List(pl.Utf8),
                "error": pl.Utf8,
                "fix": pl.Utf8,
                "excluded": pl.Boolean,
            })
        ).alias("parsed_struct")
    ).unnest("parsed_struct")

    # Build final DataFrame with parsed columns and df_cols as column names
    if colum_names is not None:
        parsed_cols_df = lines_df.select(['line_number','parsed','excluded'])
        for i, col_name in enumerate(colum_names):
            parsed_cols_df = parsed_cols_df.with_columns(
                pl.Series(col_name, lines_df["parsed"].list.get(i).cast(pl.Utf8))
            )
        
        parsed_cols_df = parsed_cols_df.drop('parsed')

    else:
        parsed_cols_df = lines_df.select(['line_number','parsed','excluded'])

    parsed_cols_df = parsed_cols_df.filter(~pl.col('excluded')).drop('excluded')
    errors_df = lines_df.select(['line_number','error','fix','excluded']).drop_nulls("error")

    if len(errors_df.filter("excluded")) > 0:
        warnings.warn(f"{len(errors_df.filter("excluded"))} rows of file {path} have failed while parsing.")

    if header_error != "":
        errors_df = pl.concat([
            pl.DataFrame({'line_number':[0],'error':['Error parsing header'],'fix':[header_error],'excluded':[False]}),
            errors_df
        ])

    return parsed_cols_df, errors_df
    



# ------------------------------
# LAZY CSV READING
# ------------------------------

def _has_balanced_quotes(path: str, quote_char: str = '"', chunk_size: int = 1 << 20) -> bool:
    """Cheaply checks whether `path` contains an even number of `quote_char`
    bytes, without loading the whole file into memory at once.

    In valid RFC4180-ish CSV, every quote character appears as part of a
    matched open/close pair around a quoted field (doubled internal quotes
    used to escape a literal quote inside a quoted field also come in
    pairs), so a well-formed file's quote count is always even. Real-world
    government GTFS feeds sometimes embed a single, unescaped literal quote
    character inside an *unquoted* field (e.g. Hebrew text using `"` as a
    gershayim/abbreviation mark, as seen in a Beersheba `trips.txt`
    `trip_headsign` like `שכונה י"א`) -- polars' CSV parser treats any `"`
    as starting a quoted region regardless of position, so that single
    stray quote makes it swallow subsequent newlines as part of a
    (nonexistent) multi-line quoted field, corrupting row boundaries for
    the rest of the file (`CSV malformed: expected N rows, actual M rows`).

    An odd count is a certain sign the file isn't validly quoted (so quote
    handling should be disabled for it); an even count doesn't guarantee
    validity, but keeps normal RFC4180-quoted files fully readable with the
    default reader. Only reads raw bytes in fixed-size chunks, so cost is a
    single linear pass, not proportional to loading the parsed CSV.
    """
    needle = quote_char.encode("utf-8")
    # A quote that is NOT next to a delimiter / line end / another quote is a literal quote inside an unquoted field (such as Hebrew
    # gershayim `ת"א`): real quoting only ever puts quotes at field boundaries or doubles them. Even when those stray quotes come in
    # an even number (Beersheba's trips.txt has 14,908) polars would still mis-parse the file, so quote handling must be disabled.
    stray = re.compile(rb"(?<![,\r\n" + re.escape(needle) + rb"])" + re.escape(needle) + rb"(?![,\r\n" + re.escape(needle) + rb"])")
    count = 0
    carry = b"\n"  # the start of the file counts as a line start (a quote there is a field-opening quote)
    first = True
    try:
        with open(path, "rb") as f:
            while chunk := f.read(chunk_size):
                if first and chunk.startswith(b"\xef\xbb\xbf"):  # UTF-8 BOM
                    chunk = chunk[3:]
                first = False
                count += chunk.count(needle)
                buf = carry + chunk
                final = len(chunk) < chunk_size
                if needle in buf:
                    # skip index 0 (carried context byte); a quote on the buffer's last byte has no following byte yet,
                    # so it is judged in the next iteration (when it is the carried context)
                    for m in stray.finditer(buf, 1):
                        if final or m.start() < len(buf) - 1:
                            return False
                carry = buf[-2:]
    except OSError:
        return True
    return count % 2 == 0


def read_csv_lazy(
    path: str,
    schema_overrides: Optional[Dict[str, pl.DataType]] = None,
    file_id: Optional[int] = None,
    check_files: bool = True,
    mandatory_cols: List[str] = MANDATORY_COLS,
    id_cols: List[str] = ID_COLS
) -> Optional[pl.LazyFrame]:
    """Lazily read a CSV (GTFS) file into a Polars LazyFrame.

    Args:
        path: The file.
        schema_overrides: ``{column: polars type}``.
        file_id: Number added as ``file_id`` (feeds loaded together).
        check_files: Validate and repair the file first.
        mandatory_cols: Columns that must exist.
        id_cols: Id columns read as text.

    Returns:
        A LazyFrame, or None when the file is missing.
    """
    if not path or not os.path.isfile(path):
        return None

    # A file with an odd number of `"` bytes can't be validly quoted CSV
    # (see `_has_balanced_quotes`) -- disable quote handling for it up
    # front rather than letting polars misinterpret a stray quote as the
    # start of a multi-line quoted field, which corrupts row boundaries for
    # the rest of the file and only surfaces later, far away, as a `CSV
    # malformed: expected N rows, actual M rows` ComputeError once the lazy
    # frame is finally collected.
    quote_char = '"' if _has_balanced_quotes(path) else None
    if quote_char is None:
        warnings.warn(
            f"File {path} has an odd number of '\"' characters (not validly "
            "quoted CSV, e.g. a literal quote embedded in an unquoted "
            "field). Reading it with quoting disabled so embedded quotes "
            "are treated as literal text instead of corrupting row "
            "boundaries."
        )

    try:
        lf = pl.scan_csv(path, infer_schema=False, raise_if_empty=False, truncate_ragged_lines=check_files, quote_char=quote_char)
    except Exception as e:
        warnings.warn(f"scan_csv failed ({e}). Falling back to read_csv.")
        try:
            lf = pl.read_csv(path, infer_schema=False, ignore_errors=check_files, truncate_ragged_lines=check_files, quote_char=quote_char).lazy()
        except Exception as e:
            warnings.warn(f"Failed to load CSV {path}: {e}")
            return None

    # GTFS optional fields left blank are routinely written as a quoted
    # empty string (`""`) rather than a bare/omitted field -- polars reads
    # that as the empty string `""`, NOT null, so any downstream
    # `.is_null()`/`.fill_null()` logic (e.g. `Feed`'s `parent_station`
    # null -> stop_id fallback, or `transitlos.stops`'s equivalent) silently
    # fails to catch it. That collapses EVERY stop lacking a real
    # `parent_station` across the WHOLE feed into one shared `""` group
    # (instead of falling back to each stop's own `stop_id`), which then
    # pools every route in the entire system into that fake shared
    # station's headway/speed/route-list aggregation -- root cause of a
    # live bug report (Concepcion, Chile: the "Concepcion" stop's popup
    # showed a nonsensical bus-level headway and "mode: bus" pooled from
    # the whole feed, not just routes actually serving that stop). Per the
    # GTFS spec an empty field means "no value provided" regardless of
    # whether it happened to be quoted, so normalizing every blank Utf8
    # value to a real null immediately after read is correct for every GTFS
    # table, not just `stops.parent_station`.
    lf = lf.with_columns(
        [
            pl.when(pl.col(c) == "").then(None).otherwise(pl.col(c)).alias(c)
            for c, dt in lf.collect_schema().items()
            if dt == pl.Utf8
        ]
    )

    if check_files:
        lf = gtfs_checker.normalize_df(lf)

    if schema_overrides:
        for col, dtype in schema_overrides.items():
            if dtype == "int|bool":
                dtype = int 
            elif dtype == "time|None":
                dtype = str 
            elif dtype == "time":
                dtype = str 
            elif dtype == "date":
                dtype = int 
            elif dtype == "date|None":
                dtype = int 
            elif dtype == "seconds":
                dtype = int 
            elif dtype == "exception_type":
                dtype = int
            elif dtype == "route_type":
                # Kept as a string here (not cast straight to int): GTFS also
                # permits named route_type values ("bus", "tram", "cable
                # car", ...), which `Routes.__read_routes` resolves via
                # `gtfs_checker.normalize_route_type` before casting to int
                # itself. Casting to int here would silently null out every
                # named value before that logic ever saw it.
                dtype = str
            elif isinstance(dtype,str):
                dtype = str

            if col in lf.collect_schema().names():
                lf = lf.with_columns(pl.col(col).cast(dtype, strict=False))

    gtfs_name = os.path.basename(os.path.dirname(path))
    lf = lf.with_columns(pl.lit(gtfs_name).alias("gtfs_name"), pl.lit(file_id).alias("file_id"))

    # Note: the `_file_<n>` disambiguation suffix used to be applied here,
    # unconditionally, to every id column of every file -- even when only a
    # single GTFS directory was being loaded (so no collision could ever
    # happen) and even for ids that don't collide across files. That made
    # every id returned by the library carry a suffix in the common case.
    # The suffix is now applied by `read_csv_list`, once all files have been
    # concatenated, and only to the specific id values that actually
    # collide across `file_id`s -- see `read_csv_list` for details.
    columns = lf.collect_schema().names()
    for col in id_cols:
        if col in columns:
            lf = lf.with_columns(
                pl.when(pl.col(col) == "").then(pl.lit(None)).otherwise(pl.col(col)).alias(col)
            )
            if col in mandatory_cols:
                lf = lf.filter(pl.col(col).is_not_null())

    return lf


def read_csv_list(
    path_list: List[str],
    schema_overrides: Optional[Dict[str, pl.DataType]] = None,
    search_files: bool = False,
    min_file_id: int = 0,
    check_files: bool = True,
    mandatory_cols: List[str] = MANDATORY_COLS,
    id_cols: List[str] = ID_COLS,
    collision_registry: Optional[Dict[str, pl.DataFrame]] = None,
) -> Optional[pl.LazyFrame]:
    """Lazily read a list of CSV files into a single concatenated LazyFrame.

    Args:
        collision_registry: Optional, as produced by
            `compute_collision_registry`. When given, id columns are
            suffixed with `_file_<n>` only for the specific values known to
            collide across directories (looked up per-column, with
            `parent_station` sharing `stop_id`'s entry); columns/values with
            no registry entry are left exactly as authored. When omitted
            (`None`), falls back to the old conservative behavior below
            (suffix every id whenever more than one file was read, or
            `min_file_id > 0`) -- callers that can't/don't compute a
            registry (e.g. `Stops.reload_stops_lf`, called after the
            registry-driven initial load already fixed each id's fate) keep
            getting a safe, if coarser, answer.
    """
    if search_files:
        path_list = [search_file(os.path.dirname(p), os.path.basename(p)) or p for p in path_list]

    _first_named = next((p for p in path_list if p), None)
    iter_paths = (
        tqdm(
            list(enumerate(path_list)),
            desc=f"[gtfs] reading {os.path.basename(_first_named)}" if _first_named else "[gtfs] reading",
            unit="file",
            mininterval=1.0,
            leave=False,
        )
        if len(path_list) > 1
        else enumerate(path_list)
    )
    file_lfs = [
        lf for i, p in iter_paths
        if (lf := read_csv_lazy(p, schema_overrides=schema_overrides, file_id=i+min_file_id, check_files=check_files, mandatory_cols=mandatory_cols, id_cols=id_cols)) is not None
    ]

    if not file_lfs:
        return None

    lf = pl.concat(file_lfs, how="diagonal_relaxed")

    # Disambiguation trade-off: id columns are only suffixed with
    # `_file_<n>` when more than one source file was actually read here.
    # With a single GTFS directory (by far the most common case) nothing
    # is suffixed, so ids come back exactly as in the source file.
    #
    # When `collision_registry` is supplied, suffixing is further narrowed
    # to just the id *values* that genuinely collide across directories
    # (computed once, up front, by `compute_collision_registry` from each
    # namespace's defining table, and shared by every table that reads that
    # namespace -- see that function's docstring for why every table must
    # agree on the same registry rather than each independently judging
    # collisions). Without a registry, the old, coarser "suffix every id
    # unconditionally" behavior applies -- see the comment further down.
    # `min_file_id > 0` means the caller is deliberately reserving file-id
    # space for other feeds it plans to merge in later (see `Feed`'s
    # `min_file_id` docstring / `concat_feeds`) -- even with a single
    # directory here, its ids must stay suffixed so they can't collide with
    # whatever else gets merged in under a different `file_id`.
    if len(file_lfs) > 1 or min_file_id > 0:
        columns = lf.collect_schema().names()
        for col in id_cols:
            if col not in columns:
                continue

            registry_col = "stop_id" if col == "parent_station" else col
            if collision_registry is not None and min_file_id == 0:
                colliding = collision_registry.get(registry_col)
                if colliding is None or colliding.height == 0:
                    # No value in this namespace collides anywhere -- leave
                    # this column untouched.
                    continue

                colliding = colliding.rename({registry_col: col}) if registry_col != col else colliding
                lf = lf.join(
                    colliding.lazy().with_columns(pl.lit(True).alias("_collides")),
                    on=col,
                    how="left",
                )
                lf = lf.with_columns(
                    pl.when(pl.col(col).is_null())
                    .then(pl.lit(None))
                    .when(pl.col("_collides").is_not_null())
                    .then(pl.concat_str([pl.col(col), pl.lit("_file_"), pl.col("file_id")]))
                    .otherwise(pl.col(col))
                    .alias(col)
                ).drop("_collides")
            else:
                lf = lf.with_columns(
                    pl.when(pl.col(col).is_null())
                    .then(pl.lit(None))
                    .otherwise(pl.concat_str([pl.col(col), pl.lit("_file_"), pl.col("file_id")]))
                    .alias(col)
                )

    return lf
