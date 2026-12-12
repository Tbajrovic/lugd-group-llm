"""LLM as group aggregator: prompt construction, output parsing and validation.

Two prompt conditions:
  * "anon"   - movies are shown as anonymous IDs (M01, M02, ...), as in the
               earlier LLM studies that used fictional rating tables;
  * "titles" - movies are shown with their real title, year and genres.
In both cases the LLM sees the members' predicted ratings (1-5, one decimal)
for the same candidate pool that the classical strategies use.
"""
import json
import re

SYSTEM_PROMPT = (
    "You are a group recommender system. A group of friends wants to watch movies "
    "together. You receive each member's predicted rating (1 = dislike, 5 = love) "
    "for a set of candidate movies. Recommend the movies that are best for the "
    "group as a whole."
)

TASK_TEMPLATE = """Group of {n} members. Candidate movies: {m}.

{movie_block}
Predicted ratings (rows = members, columns = movies):
{table}

Choose exactly {k} different movies from the candidates and rank them from best to worst for the group.
Answer only with JSON in this format:
{{"ranking": ["<id>", ...], "explanation": "<one or two sentences on how you balanced the members>"}}"""


def movie_ids(n):
    return [f"M{j+1:02d}" for j in range(n)]


def build_prompt(pred_ratings, condition="anon", movies_meta=None, k=10):
    """pred_ratings: (n_members, n_candidates) predicted ratings on the 1-5 scale.
    movies_meta: list of dicts with clean_title, year, genres (needed for 'titles')."""
    n, m = pred_ratings.shape
    ids = movie_ids(m)
    if condition == "titles":
        lines = [f"{ids[j]}: {mv['clean_title']} ({mv['year']}) - {mv['genres'].replace('|', ', ')}"
                 for j, mv in enumerate(movies_meta)]
        movie_block = "Movies:\n" + "\n".join(lines) + "\n"
    else:
        movie_block = ""
    header = "        " + " ".join(f"{i:>4s}" for i in ids)
    rows = [f"User {u+1:<3d}" + " ".join(f"{pred_ratings[u, j]:4.1f}" for j in range(m))
            for u in range(n)]
    table = header + "\n" + "\n".join(rows)
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": TASK_TEMPLATE.format(n=n, m=m, movie_block=movie_block,
                                                             table=table, k=k)}]


def parse_response(text, n_candidates, k=10):
    """Returns (ranking as candidate indices, explanation, error flags).

    Errors are recorded, not hidden: broken JSON, IDs outside the pool,
    duplicates and wrong list length all count as invalid output. The
    ranking is repaired (invalid IDs and duplicates dropped) so the list can
    still be scored, and the repair is reported in the flags.
    """
    flags = {"json_error": False, "out_of_pool": 0, "duplicates": 0, "wrong_length": False}
    valid_ids = {f"M{j+1:02d}": j for j in range(n_candidates)}
    data = None
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            data = None
    if data is None or "ranking" not in data:
        flags["json_error"] = True
        raw = re.findall(r"M\d{2}", text)
        explanation = ""
    else:
        raw = [str(x).strip() for x in data.get("ranking", [])]
        explanation = str(data.get("explanation", ""))
    ranking, seen = [], set()
    for r in raw:
        r = r.upper()
        if r not in valid_ids:
            flags["out_of_pool"] += 1
            continue
        if r in seen:
            flags["duplicates"] += 1
            continue
        seen.add(r)
        ranking.append(valid_ids[r])
    if len(raw) != k:
        flags["wrong_length"] = True
    return ranking[:k], explanation, flags


def count_ratings_in_prompt(n_members, n_candidates):
    return n_members * n_candidates


def run_hf_pipeline(messages_list, model_name="Qwen/Qwen2.5-7B-Instruct", max_new_tokens=300):
    """Runs a local open model in Colab (GPU). Imported lazily so the rest of
    the code works without transformers installed."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16))
    outputs = []
    for msgs in messages_list:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
        outputs.append(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
    return outputs
