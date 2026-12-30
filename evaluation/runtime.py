"""Capture model identities and runtime metadata for reproducibility."""
import json,platform,sys
from urllib.request import urlopen
def runtime_metadata(backend,configs):
    out={"python":sys.version.split()[0],"platform":platform.platform(),"ollama_models":{}}
    if backend=="ollama":
        try:
            with urlopen("http://127.0.0.1:11434/api/tags",timeout=10) as f: payload=json.load(f)
            installed={m.get("name") or m.get("model"):m.get("digest") for m in payload.get("models",[])}
            required={c["model"] for c in configs}|{c["embedding_model"] for c in configs if c.get("embedding_model")}
            def digest_for(model):
                exact=installed.get(model)
                if exact:return exact
                return installed.get(model+":latest") if ":" not in model.rsplit("/",1)[-1] else None
            out["ollama_models"]={m:digest_for(m) for m in sorted(required)}
            missing=[m for m in required if not digest_for(m)]
            if missing: raise RuntimeError("Missing required local model(s): "+", ".join(sorted(missing)))
        except Exception as e: raise RuntimeError(f"Cannot verify local Ollama models: {e}") from e
    return out
