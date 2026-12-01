"""One name per run, derived from its config.

    <model>-<method>-<languages>-<hours>h[-cnn][-homog][-u<N>]-v<N>[-<tag>]

  model      the model's name on the SLSB leaderboard (wavlm-large, xlsr300m, ...)
  method     copt | adapter | lora | gclora                    (pretrain.pecopt.method)
  languages  si-ta                                            (select.language_mix)
  hours      hours of audio the run trains on                  (select.target_hours)
  cnn        the CNN feature encoder trains                    (freeze_feature_encoder: false)
  homog      language-homogeneous updates                      (pretrain.language_batching)
  u<N>       the planned number of updates (pretrain.max_updates), only when it is not the
             default of 67.5 per hour (13,500 at 200 h, 6,750 at 100 h)
  v<N>       the pipeline version (VERSION below), always shown
  tag        free text for anything the tokens above do not show (e.g. smoke)

A name is fixed when the run starts, so it carries only what is known then. It never
carries a pass count: the passes a checkpoint has made depend on which checkpoint is
selected and on the real (not padded) audio per update, and are recorded after the fact.
(The models released before this convention end in -p<N>, their measured passes; no name
made here can end that way.)

The name is the run's folder under models/, reports/ and logs/, its ssl-pretraining run on
DagsHub and its SLSB leaderboard row. Data shared between runs is named by its data id,
`<languages>-<hours>h[-<tag>]`. Nothing here is typed by hand, so a name cannot claim a
setting the config does not have: an overlay that changes a setting no token shows needs a
`tag` (pipeline.common.schema.load_raw_params), and run.json records the config the name
stands for (pipeline.common.tracking.check_run_folder).
"""

import hashlib
import json
import re

# Order is the order in names (si-ta, never ta-si).
LANGUAGE_CODES = {"sinhala": "si", "tamil": "ta"}
METHOD_TOKENS = {
    "full_copt": "copt",
    "residual_adapter": "adapter",
    "lora": "lora",
    "gc_lora": "gclora",
}
# The pipeline version: bump it in any commit that changes what training computes without a
# config change showing it (a fixed trainer bug, a new default), so runs made by different
# code never share a name or a run folder. 1: the branches before the unified pipeline (the
# released -p<N> models). 2: the unified pipeline on main.
VERSION = 2
DEFAULT_UPDATES_PER_HOUR = 67.5  # 13,500 updates at 200 h: about 30 planned passes
TAG_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")
# Tokens a tag may not contain, so a tag can never read as a pass, update or version count.
RESERVED_TOKEN_RE = re.compile(r"[puv]\d+(?:\.\d+)?")


def hours_str(hours: float) -> str:
    hours = round(float(hours), 3)
    return str(int(hours)) if hours.is_integer() else f"{hours:g}"


def check_tag(tag: str | None) -> str | None:
    if tag is None:
        return None
    if not TAG_RE.fullmatch(tag):
        raise ValueError(f"tag {tag!r} must be lower-case letters, digits, '.' and '-'")
    reserved = [part for part in tag.split("-") if RESERVED_TOKEN_RE.fullmatch(part)]
    if reserved:
        raise ValueError(
            f"tag {tag!r} contains {reserved}, which would read as a pass (p), update (u) or "
            f"version (v) count in the run name"
        )
    return tag


def check_run_name(name: str | None, model: str) -> str | None:
    """A hand-set name (`run_name:`) must still follow the convention where it matters: start
    with the model, carry this pipeline version (-v<VERSION>), and never a pass count. It
    replaces the derived name, so nothing else would stop it claiming another run's identity."""
    if name is None:
        return None
    if not TAG_RE.fullmatch(name):
        raise ValueError(f"run_name {name!r} must be lower-case letters, digits, '.' and '-'")
    if not name.startswith(f"{model}-"):
        raise ValueError(f"run_name {name!r} must start with the model's name, {model}-")
    parts = name.split("-")
    if f"v{VERSION}" not in parts:
        raise ValueError(
            f"run_name {name!r} must contain the pipeline version token -v{VERSION}, like every "
            f"derived name (e.g. {model}-copt-si-ta-200h-v{VERSION}-<tag>)"
        )
    counts = [part for part in parts if re.fullmatch(r"[pv]\d+(?:\.\d+)?", part)]
    if counts != [f"v{VERSION}"]:
        raise ValueError(
            f"run_name {name!r} contains {counts}: a name carries exactly one version token "
            f"(-v{VERSION}) and no pass count (p<N>)"
        )
    return name


def languages_token(languages) -> str:
    unknown = sorted(set(languages) - set(LANGUAGE_CODES))
    if unknown:
        raise ValueError(f"no language code for {unknown}; known: {sorted(LANGUAGE_CODES)}")
    return "-".join(code for lang, code in LANGUAGE_CODES.items() if lang in languages)


def data_id(languages, hours: float, data_tag: str | None = None) -> str:
    """Name of a selection (manifests, shards, labels): si-ta-200h, si-ta-1h-smoke."""
    return "-".join(
        [languages_token(languages), f"{hours_str(hours)}h"] + ([data_tag] if data_tag else [])
    )


def passes(max_updates: int, target_batch_seconds: float, hours: float) -> float:
    """Planned passes over the training audio: updates x padded seconds per update / seconds
    of audio. An upper estimate (real audio per update is below the padded budget), so it
    is a tag on the run, never part of its name."""
    return max_updates * target_batch_seconds / (hours * 3600)


def default_updates(hours: float) -> int:
    """The standard training length for this much audio."""
    return round(hours * DEFAULT_UPDATES_PER_HOUR)


def updates_token(max_updates: int, hours: float) -> str | None:
    """u<N> for a run that is not the standard length for its hours, else None."""
    return None if max_updates == default_updates(hours) else f"u{max_updates}"


def run_name(
    model: str,
    method: str,
    languages,
    hours: float,
    cnn_trains: bool,
    max_updates: int,
    homogeneous: bool,
    tag: str | None = None,
) -> str:
    tokens = [model, METHOD_TOKENS[method], languages_token(languages), f"{hours_str(hours)}h"]
    if cnn_trains:
        tokens.append("cnn")
    if homogeneous:
        tokens.append("homog")
    u = updates_token(max_updates, hours)
    if u:
        tokens.append(u)
    tokens.append(f"v{VERSION}")
    if tag:
        tokens.append(tag)
    return "-".join(tokens)


def fingerprint(config: dict) -> str:
    """Stable short hash of a JSON-able config."""
    blob = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def changed_keys(before, after, prefix: str = "") -> list[str]:
    """Dotted keys whose value differs between two nested dicts."""
    if isinstance(before, dict) and isinstance(after, dict):
        out = []
        for key in sorted(set(before) | set(after)):
            out += changed_keys(before.get(key), after.get(key), f"{prefix}{key}.")
        return out
    return [] if before == after else [prefix.rstrip(".")]


def main(argv=None) -> None:
    """Print a run's name (or with --frozen, its model's frozen baseline name), for make and
    tmux: python -m pipeline.common.naming --config params-wavlm.yaml --variant ... --tag ..."""
    import argparse

    from pipeline.common.schema import add_run_args, load_params, variants_arg

    parser = argparse.ArgumentParser(description=main.__doc__)
    add_run_args(parser)
    parser.add_argument("--frozen", action="store_true", help="the frozen baseline's name")
    parser.add_argument("--data-id", action="store_true", help="the run's data id instead")
    args = parser.parse_args(argv)
    _, params = load_params(args.config, variants_arg(args.variant), args.tag)
    if args.frozen:
        from pipeline.eval.benchmark import frozen_name

        print(frozen_name(params.model_key))
    elif args.data_id:
        print(params.data_id)
    else:
        print(params.run)


if __name__ == "__main__":
    main()
