# memrl/run/mmmu_runner.py
"""MMMU Pro benchmark runner.

Single-turn multimodal multiple-choice QA runner supporting three MMMU Pro
variants: ``standard_10`` (10 options), ``standard_4`` (4 options), and
``vision`` (screenshot-based).  Follows the ERQA runner's RL loop with
MMMU-specific image placeholder replacement and answer parsing.
"""

import ast
import base64
import glob
import hashlib
import json
import logging
import os
import re
import string
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..providers.llm import OpenAILLM
from ..providers.embedding import OpenAIEmbedder
from ..service.memory_service import MemoryService
from ..service.value_driven import RLConfig
from .base_runner import BaseRunner
from .selfrag_utils import (
    is_selfrag_sampling_algorithm,
    log_self_rag_prompt_text,
    plan_self_rag_retrieval,
    rerank_self_rag_memories,
    summarize_messages_for_log,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VARIANT_DIRS = {
    "standard_10": "standard (10 options)",
    "standard_4": "standard (4 options)",
    "vision": "vision",
}

OPTION_LETTERS = list(string.ascii_uppercase)  # A-Z (supports up to 26 options)

SYSTEM_PROMPT_STANDARD = (
    "Answer the following multiple choice question. "
    "The last line of your response should be of the following format: "
    "'Answer: $LETTER' (without quotes) where LETTER is one of the options. "
    "Think step by step before answering."
)

SYSTEM_PROMPT_VISION = (
    "Write out the multiple-choice question shown in the image and then solve it. "
    "The last line of your response should be of the following format: "
    "'Answer: $LETTER' (without quotes) where LETTER is one of the options. "
    "Think step by step before answering."
)

# ---------------------------------------------------------------------------
# Answer parsing (adapted from 3rdparty/MMMU/mmmu/utils/eval_utils.py)
# ---------------------------------------------------------------------------


def parse_multi_choice_response(
    response: str,
    all_choices: List[str],
    index2ans: Dict[str, str],
) -> Optional[str]:
    """Parse MC answer from LLM response. Returns letter or None."""
    if not response:
        return None

    # 1. Try "Answer: X" (MMMU-Pro preferred format)
    m = re.search(r"[Aa]nswer\s*:\s*([A-Ja-j])\b", response)
    if m:
        return m.group(1).upper()

    # Strip punctuation and pad
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    padded = " " + response + " "

    candidates = []
    ans_with_brack = False

    # 2. Try (A), (B), ...
    for choice in all_choices:
        if f"({choice})" in padded:
            candidates.append(choice)
            ans_with_brack = True

    # 3. Try " A ", " B ", ...
    if not candidates:
        for choice in all_choices:
            if f" {choice} " in padded:
                candidates.append(choice)

    # 4. Content matching (if response is long enough)
    if not candidates and len(padded.split()) > 5:
        for idx, ans in index2ans.items():
            if ans.lower() in padded.lower():
                candidates.append(idx)

    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    # Multiple candidates: pick the last one mentioned
    start_indexes = []
    if ans_with_brack:
        for can in candidates:
            start_indexes.append(padded.rfind(f"({can})"))
    else:
        for can in candidates:
            start_indexes.append(padded.rfind(f" {can} "))
    return candidates[int(np.argmax(start_indexes))]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class MMMURunner(BaseRunner):
    """Runner for MMMU Pro benchmark with full RL integration."""

    # ------------------------------------------------------------------ init

    def __init__(
        self,
        root: Path,
        memory_service: MemoryService,
        llm_provider: OpenAILLM,
        embedding_provider: OpenAIEmbedder,
        exp_name: str,
        data_dir: str,
        mmmu_variant: str = "standard_10",
        num_epochs: int = 20,
        batch_size: int = 32,
        rl_config: Optional[RLConfig] = None,
        retrieve_k: int = 5,
        mode: str = "train",
        random_seed: int = 42,
        valid_interval: int = 1,
        train_valid_split: float = 0.8,
        start_epoch: int = 0,
        algorithm: str = "memq",
        memrl_update_mode: str = "batch",
        memq_update_mode: str = "epoch",
        val_before_train: bool = True,
        mem2skill_config: Optional[Any] = None,
        tb_log_dir: Optional[str] = None,
        tb_overwrite: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        resume_checkpoint_path: Optional[str] = None,
    ):
        self.root = Path(root)
        self.memory_service = memory_service
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider
        self.exp_name = exp_name
        self.data_dir = data_dir
        self.mmmu_variant = mmmu_variant
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.rl_config = rl_config
        self.retrieve_k = retrieve_k
        self.mode = mode
        self.random_seed = random_seed
        self.valid_interval = valid_interval
        self.train_valid_split = train_valid_split
        self.start_epoch = start_epoch
        self._resume_checkpoint_path = resume_checkpoint_path
        self.algorithm = algorithm
        self.memrl_update_mode = memrl_update_mode.lower().strip()
        self.memq_update_mode = memq_update_mode.lower().strip()
        self.val_before_train = val_before_train
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.results_log: List[Dict[str, Any]] = []

        if mem2skill_config is not None:
            self.memory_service._mem2skill_config = mem2skill_config

        self.is_vision = mmmu_variant == "vision"
        self.num_options = 4 if mmmu_variant == "standard_4" else 10
        self.system_prompt = SYSTEM_PROMPT_VISION if self.is_vision else SYSTEM_PROMPT_STANDARD

        self._load_data()

        self.epoch_splits = [list(self.train_indices) for _ in range(self.num_epochs)]

        out_dir = self.root / "results" / "mmmu"
        run_id = time.strftime("%Y%m%d-%H%M%S")
        self.ck_dir = out_dir / f"exp_{self.exp_name}_{run_id}"
        self.ck_dir.mkdir(parents=True, exist_ok=True)

        from .tb_utils import init_tb_writer
        _default_tb = self.root / "logs" / "tensorboard" / f"exp_{self.exp_name}_{run_id}"
        self.writer, _tb_dir = init_tb_writer(
            default_dir=_default_tb, tb_log_dir=tb_log_dir, tb_overwrite=tb_overwrite,
        )
        logger.info(f"TensorBoard logs: {_tb_dir}")

        self._cum_success_ids: Set[str] = set()
        self._cum_total = len(self.train_indices)

    # --------------------------------------------------------------- data I/O

    @staticmethod
    def _encode_image(img_data: Any) -> Optional[Tuple[str, str]]:
        """Encode image bytes to (data_url, md5_hash). Returns None if no data."""
        if img_data is None:
            return None
        img_bytes = img_data.get("bytes", b"") if isinstance(img_data, dict) else b""
        if not img_bytes:
            return None
        mime = "image/jpeg" if img_bytes[:2] == b"\xff\xd8" else "image/png"
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        data_url = f"data:{mime};base64,{b64}"
        md5 = hashlib.md5(img_bytes).hexdigest()
        return data_url, md5

    def _load_data(self) -> None:
        """Load Parquet files for the selected variant, decode images, split."""
        subdir = VARIANT_DIRS.get(self.mmmu_variant)
        if subdir is None:
            raise ValueError(
                f"Unknown variant '{self.mmmu_variant}'. Choose from: {list(VARIANT_DIRS.keys())}"
            )
        parquet_dir = os.path.join(self.data_dir, subdir)
        files = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
        if not files:
            raise FileNotFoundError(f"No parquet files in {parquet_dir}")

        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        logger.info(f"Loaded {len(df)} MMMU Pro examples (variant={self.mmmu_variant}) from {parquet_dir}")

        # Parse options string to list
        def parse_options(opt):
            if isinstance(opt, list):
                return opt
            try:
                return ast.literal_eval(opt)
            except Exception:
                return [opt]

        df["options_list"] = df["options"].apply(parse_options)

        # Decode and cache images
        self._image_cache: Dict[str, List[str]] = {}  # id -> list of data URLs
        self._image_ids_cache: Dict[str, List[str]] = {}  # id -> list of MD5s

        for _, row in df.iterrows():
            qid = str(row["id"])
            urls, ids = [], []

            if self.is_vision:
                result = self._encode_image(row.get("image"))
                if result:
                    urls.append(result[0])
                    ids.append(result[1])
            else:
                for i in range(1, 8):
                    col = f"image_{i}"
                    if col in row.index:
                        result = self._encode_image(row[col])
                        if result:
                            urls.append(result[0])
                            ids.append(result[1])

            self._image_cache[qid] = urls
            self._image_ids_cache[qid] = ids

        # Build reverse lookup: image MD5 -> data URL
        self._image_store: Dict[str, str] = {}
        for qid in self._image_cache:
            for url, md5 in zip(self._image_cache[qid], self._image_ids_cache[qid]):
                self._image_store[md5] = url

        # Train/valid split
        np.random.seed(self.random_seed)
        all_ids = df["id"].astype(str).tolist()
        np.random.shuffle(all_ids)
        split_idx = int(len(all_ids) * self.train_valid_split)
        train_ids = all_ids[:split_idx]
        valid_ids = all_ids[split_idx:]

        self._all_lookup: Dict[str, pd.Series] = {
            str(row["id"]): row for _, row in df.iterrows()
        }
        self._train_lookup = {qid: self._all_lookup[qid] for qid in train_ids}
        self._valid_lookup = {qid: self._all_lookup[qid] for qid in valid_ids}
        self.train_indices = train_ids

        logger.info(f"Split: {len(train_ids)} train, {len(valid_ids)} valid (ratio={self.train_valid_split})")

    # ------------------------------------------------- prompt construction

    @staticmethod
    def _format_options(options_list: List[str], num_options: int = 10) -> str:
        """Format options as 'A. ...\nB. ...\n...'"""
        lines = []
        for i, opt in enumerate(options_list[:num_options]):
            lines.append(f"{OPTION_LETTERS[i]}. {opt}")
        return "\n".join(lines)

    def _build_multimodal_content(
        self,
        row: pd.Series,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Build interleaved text+image content. Returns (content_list, question_text_for_memory)."""
        qid = str(row["id"])
        data_urls = self._image_cache.get(qid, [])
        options_list = row.get("options_list", [])
        formatted_options = self._format_options(options_list, self.num_options)

        content: List[Dict[str, Any]] = []

        if self.is_vision:
            # Vision: single screenshot contains question + options
            if data_urls:
                content.append({"type": "image_url", "image_url": {"url": data_urls[0]}})
            content.append({"type": "text", "text": "Look at the image above and answer the question."})
            question_text = f"[MMMU vision question] Options: {formatted_options}"
        else:
            # Standard: replace <image N> placeholders with actual images
            question = str(row.get("question", ""))
            # Split question around <image N> placeholders
            parts = re.split(r"(<image \d+>)", question)
            for part in parts:
                m = re.match(r"<image (\d+)>", part)
                if m:
                    img_idx = int(m.group(1)) - 1  # 0-indexed
                    if 0 <= img_idx < len(data_urls):
                        content.append({"type": "image_url", "image_url": {"url": data_urls[img_idx]}})
                    else:
                        content.append({"type": "text", "text": part})  # Keep placeholder if no image
                elif part.strip():
                    content.append({"type": "text", "text": part})

            # Append formatted options
            content.append({"type": "text", "text": f"\n\n{formatted_options}"})
            question_text = question + "\n" + formatted_options

        return content, question_text

    def _build_messages(
        self,
        multimodal_content: List[Dict[str, Any]],
        memory_context: Optional[str] = None,
        skill_context: Optional[str] = None,
        memory_images: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt}
        ]
        if skill_context:
            messages.append({"role": "user", "content": skill_context})
        if memory_context:
            if memory_images:
                mem_content: List[Dict[str, Any]] = [{"type": "text", "text": memory_context}]
                for img in memory_images:
                    mem_content.append({"type": "image_url", "image_url": {"url": img["url"]}})
                messages.append({"role": "user", "content": mem_content})
            else:
                messages.append({"role": "user", "content": memory_context})
        messages.append({"role": "user", "content": multimodal_content})
        return messages

    # -------------------------------------------------------- answer parsing

    def _extract_answer(self, text: str, options_list: List[str]) -> Optional[str]:
        """Parse MC answer from LLM response."""
        choices = OPTION_LETTERS[: len(options_list)]
        index2ans = {OPTION_LETTERS[i]: opt for i, opt in enumerate(options_list)}
        return parse_multi_choice_response(text, choices, index2ans)

    @staticmethod
    def _evaluate_answer(predicted: Optional[str], gold: str) -> bool:
        if predicted is None:
            return False
        return predicted.strip().upper() == gold.strip().upper()

    # -------------------------------------------------------- memory formatting

    def _format_memory_context(self, processed_mems: Dict[str, List[dict]]) -> Tuple[Optional[str], List[str]]:
        """Format retrieved memories into context string and collect image IDs."""
        success_mems = processed_mems.get("successed", [])
        failed_mems = processed_mems.get("failed", [])
        all_image_ids: List[str] = []
        if not success_mems and not failed_mems:
            return None, all_image_ids
        parts = ["You have memories from past questions. Use them if relevant:"]
        if success_mems:
            formatted = [m.get("content", "") for m in success_mems if m.get("content")]
            if formatted:
                parts.append("--- SUCCESSFUL APPROACHES ---\n" + "\n\n".join(formatted))
            for m in success_mems:
                all_image_ids.extend(self._extract_mem_image_ids(m))
        if failed_mems:
            formatted = [m.get("content", "") for m in failed_mems if m.get("content")]
            if formatted:
                parts.append("--- FAILED APPROACHES ---\n" + "\n\n".join(formatted))
            for m in failed_mems:
                all_image_ids.extend(self._extract_mem_image_ids(m))
        return "\n\n".join(parts), all_image_ids

    def process_retrieve_mems(self, retrieved_mems: List[dict]) -> Dict[str, List[dict]]:
        success_mems, failed_mems = [], []
        for mem in retrieved_mems:
            metadata = mem.get("metadata", {})
            is_success = metadata.get("success", False) if isinstance(metadata, dict) else getattr(metadata, "success", False)
            (success_mems if is_success else failed_mems).append(mem)
        result: Dict[str, List[dict]] = {}
        if success_mems:
            result["successed"] = success_mems
        if failed_mems:
            result["failed"] = failed_mems
        return result

    def _fetch_images_by_ids(self, image_ids: List[str]) -> List[Dict[str, Any]]:
        """Resolve image MD5 hashes to data URL dicts for multimodal messages."""
        return [{"url": self._image_store[iid]} for iid in (image_ids or []) if iid in self._image_store]

    def _extract_mem_image_ids(self, mem: Dict[str, Any]) -> List[str]:
        """Extract image_ids list from a memory's metadata."""
        md = mem.get("metadata", {})
        if isinstance(md, dict):
            ids = md.get("image_ids", [])
        else:
            ids = getattr(md, "image_ids", []) or []
        return [str(x) for x in ids if x]

    # ---------------------------------------------------- single-task sampling

    def _sample_single(
        self,
        sample_id: str,
        phase: str = "train",
        custom_lookup: Optional[Dict[str, pd.Series]] = None,
    ) -> Dict[str, Any]:
        lookup = custom_lookup or self._train_lookup
        row = lookup[sample_id]
        gold = str(row["answer"]).strip()
        subject = str(row.get("subject", "Unknown"))
        options_list = row.get("options_list", [])
        image_ids = self._image_ids_cache.get(sample_id, [])

        # Build multimodal content and get text for retrieval
        multimodal_content, question_text = self._build_multimodal_content(row)

        selfrag_mode = is_selfrag_sampling_algorithm(self.algorithm)
        retrieval_query = question_text
        retrieval_k = max(0, int(self.retrieve_k))
        disable_retrieval = retrieval_k <= 0
        self_rag_score = 0.0
        self_rag_rationale = ""
        self_rag_rerank: List[Dict[str, Any]] = []
        retrieved_before_rerank_count = 0
        selected_after_rerank_count = 0

        if selfrag_mode and retrieval_k > 0:
            plan_threshold = (
                float(getattr(self.rl_config, "tau", 0.5))
                if self.rl_config is not None
                else 0.5
            )
            plan = plan_self_rag_retrieval(
                llm_provider=self.llm_provider,
                task_description=question_text,
                default_k=retrieval_k,
                threshold=plan_threshold,
                sample_index=sample_id,
                logger_obj=logger,
            )
            retrieval_query = plan.query
            retrieval_k = plan.top_k
            self_rag_score = float(plan.retrieval_score)
            self_rag_rationale = plan.rationale
            disable_retrieval = not bool(plan.use_retrieval)
            logger.info(
                f"[Self-RAG] sample={sample_id} use_retrieval={not disable_retrieval} "
                f"score={self_rag_score:.3f} top_k={retrieval_k} "
                f"query={retrieval_query[:120]!r}"
            )

        # 1. Retrieve memories (text-only)
        tau = getattr(self.rl_config, "sim_threshold", getattr(self.rl_config, "tau", 0.0))
        selected_mems: List[Dict[str, Any]] = []
        topk_queries: List[Tuple[str, float]] = []
        if not disable_retrieval and retrieval_k > 0:
            ret = self.memory_service.retrieve_query(
                retrieval_query,
                k=retrieval_k,
                threshold=tau,
            )
            if isinstance(ret, tuple):
                selected_mems, topk_queries = ret[0].get("selected", []), ret[1]
            else:
                selected_mems, topk_queries = [], []

            if selfrag_mode:
                retrieved_before_rerank_count = len(selected_mems)

            if selfrag_mode and selected_mems:
                selected_mems, self_rag_rerank = rerank_self_rag_memories(
                    llm_provider=self.llm_provider,
                    task_description=question_text,
                    retrieved_mems=selected_mems,
                    top_k=retrieval_k,
                    sample_index=sample_id,
                    logger_obj=logger,
                )
            if selfrag_mode:
                selected_after_rerank_count = len(selected_mems)
                logger.info(
                    f"[Self-RAG] sample={sample_id} "
                    f"retrieved_before_rerank={retrieved_before_rerank_count} "
                    f"selected_after_rerank={selected_after_rerank_count}"
                )
        elif selfrag_mode:
            logger.info(
                f"[Self-RAG] sample={sample_id} "
                "retrieved_before_rerank=0 selected_after_rerank=0"
            )
        processed_mems = self.process_retrieve_mems(selected_mems)

        # 2. Skills
        selected_skills: list = []
        skill_context: Optional[str] = None
        m2s_cfg = getattr(self.memory_service, "_mem2skill_config", None)
        if m2s_cfg is not None and getattr(m2s_cfg, "enabled", False):
            try:
                selected_skills = self.memory_service.select_skills(question_text) or []
                if selected_skills:
                    skill_text = "\n".join(s.get("content", "") for s in selected_skills if s.get("content"))
                    if skill_text.strip():
                        skill_context = f"[Relevant Skills]\n{skill_text}"
            except Exception as e:
                logger.warning(f"Skill selection failed: {e}")

        # 3. Build messages
        memory_context, memory_image_ids = self._format_memory_context(processed_mems)

        # Cap memory images: leave room for task images within a 16-image budget
        max_mem_images = getattr(self, "_max_memory_images", 10)
        n_task_images = len(self._image_cache.get(sample_id, []))
        mem_img_budget = min(max_mem_images, max(0, 16 - n_task_images))
        memory_images = self._fetch_images_by_ids(memory_image_ids[:mem_img_budget]) if memory_image_ids else None

        messages = self._build_messages(multimodal_content, memory_context, skill_context, memory_images=memory_images)
        if selfrag_mode:
            log_self_rag_prompt_text(
                logger_obj=logger,
                sample_index=sample_id,
                phase="trajectory_messages",
                text=summarize_messages_for_log(messages),
            )

        # 4. Call LLM
        llm_output = ""
        try:
            llm_output = self.llm_provider.generate(
                messages, temperature=self.temperature, max_tokens=self.max_tokens,
            )
        except Exception as e:
            logger.error(f"LLM generation failed for {sample_id}: {e}")

        # 5. Extract and evaluate
        predicted = self._extract_answer(llm_output, options_list)
        success = self._evaluate_answer(predicted, gold)

        formatted_options = self._format_options(options_list, self.num_options)
        n_images = len(self._image_cache.get(sample_id, []))
        trajectory_text = (
            f"QUESTION\n{question_text}\n[{n_images} image(s)]\n\n"
            f"ANSWER\n{llm_output}\n"
        )

        return {
            "sample_index": sample_id,
            "task_description": question_text,
            "trajectory": trajectory_text,
            "success": success,
            "steps": 1,
            "predicted_answer": predicted,
            "gold_answer": gold,
            "subject": subject,
            "n_images": n_images,
            "image_ids": image_ids,
            "retrieved_mems": processed_mems,
            "retrieved_queries": topk_queries,
            "selected_skills": selected_skills,
            "self_rag_use_retrieval": (not disable_retrieval) if selfrag_mode else None,
            "self_rag_retrieval_score": float(self_rag_score) if selfrag_mode else None,
            "self_rag_rationale": self_rag_rationale if selfrag_mode else None,
            "self_rag_rerank": self_rag_rerank if selfrag_mode else [],
            "self_rag_retrieved_before_rerank": (
                int(retrieved_before_rerank_count) if selfrag_mode else None
            ),
            "self_rag_selected_after_rerank": (
                int(selected_after_rerank_count) if selfrag_mode else None
            ),
        }

    # --------------------------------------------------- batch sampling

    def _sample_from_indices(
        self, indices: List[str], phase: str = "train",
        custom_lookup: Optional[Dict[str, pd.Series]] = None,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=self.batch_size) as executor:
            future_to_idx = {
                executor.submit(self._sample_single, idx, phase, custom_lookup): idx
                for idx in indices
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results.append(future.result())
                except Exception as e:
                    logger.error(f"Failed to sample {idx}: {e}", exc_info=True)
        return results

    # ------------------------------------------------------------ evaluation

    def _evaluate(self, eval_lookup: Dict[str, pd.Series], eval_type: str, after_epoch: int) -> None:
        if not eval_lookup:
            return
        logger.info(f"\n--- Starting {eval_type} Evaluation (after Epoch {after_epoch}) ---")
        eval_keys = sorted(eval_lookup.keys())
        logger.info(f"Evaluating on {len(eval_keys)} samples...")

        num_mb = int(np.ceil(len(eval_keys) / self.batch_size))
        eval_mbs = [eval_keys[i * self.batch_size:(i + 1) * self.batch_size] for i in range(num_mb)]

        eval_trajs: List[Dict[str, Any]] = []
        for mb_keys in tqdm(eval_mbs, desc=f"{eval_type} Evaluation"):
            eval_trajs.extend(self._sample_from_indices(mb_keys, "eval", eval_lookup))

        if not eval_trajs:
            self.writer.add_scalar(f"Evaluation/Success_Rate/{eval_type}", 0.0, after_epoch)
            return

        successes = sum(1 for t in eval_trajs if t["success"])
        success_rate = successes / len(eval_trajs)
        logger.info(f"--- {eval_type} Complete: {success_rate:.2%} ({successes}/{len(eval_trajs)}) ---")

        # Per-subject breakdown
        from collections import defaultdict
        subj_stats = defaultdict(lambda: {"total": 0, "correct": 0})
        for t in eval_trajs:
            s = t.get("subject", "Unknown")
            subj_stats[s]["total"] += 1
            if t["success"]:
                subj_stats[s]["correct"] += 1
        for s, st in sorted(subj_stats.items()):
            r = st["correct"] / st["total"] if st["total"] else 0
            logger.info(f"  {s}: {r:.2%} ({st['correct']}/{st['total']})")

        self.writer.add_scalar(f"Evaluation/Success_Rate/{eval_type}", success_rate, after_epoch)
        self.results_log.append({
            "epoch": f"eval_s{after_epoch}", "after_epoch": after_epoch,
            "mode": eval_type, "success": success_rate, "steps": 1.0,
        })

        # Save per-sample evaluation trajectories as JSONL
        eval_dir = self.ck_dir / "eval_trajectories"
        eval_dir.mkdir(parents=True, exist_ok=True)
        eval_path = eval_dir / f"eval_epoch_{after_epoch}.jsonl"
        with open(eval_path, "w", encoding="utf-8") as f:
            for t in eval_trajs:
                record = {
                    "sample_index": t.get("sample_index"),
                    "question_type": t.get("subject", ""),
                    "success": t.get("success"),
                    "predicted_answer": t.get("predicted_answer"),
                    "gold_answer": t.get("gold_answer"),
                    "trajectory": t.get("trajectory"),
                    "n_images": t.get("n_images", 0),
                    "image_ids": t.get("image_ids", []),
                    "n_retrieved_success": len(t.get("retrieved_mems", {}).get("successed", [])),
                    "n_retrieved_failed": len(t.get("retrieved_mems", {}).get("failed", [])),
                    "retrieved_mem_ids": [
                        m.get("memory_id", "")
                        for mems in t.get("retrieved_mems", {}).values()
                        for m in mems
                    ],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.info(f"Saved {len(eval_trajs)} eval trajectories to {eval_path}")

    # ------------------------------------------------------ cumulative tracking

    def _update_cum_success(self, trajectories: List[Dict[str, Any]]) -> None:
        for t in trajectories:
            if t.get("sample_index") and t.get("success"):
                self._cum_success_ids.add(str(t["sample_index"]))

    def _current_cum_acc(self) -> float:
        return len(self._cum_success_ids) / self._cum_total if self._cum_total > 0 else 0.0

    # --------------------------------------------------- checkpoint

    def _save_runner_metrics(self, snapshot_dir: str) -> None:
        path = os.path.join(snapshot_dir, "runner_metrics.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"cum_success_ids": sorted(self._cum_success_ids)}, f)

    def _load_runner_metrics(self, snapshot_dir: str) -> None:
        path = os.path.join(snapshot_dir, "runner_metrics.json")
        if not os.path.isfile(path):
            return
        with open(path) as f:
            self._cum_success_ids = set(json.load(f).get("cum_success_ids", []))
        logger.info(f"Restored {len(self._cum_success_ids)} cum_success_ids")

    @staticmethod
    def _add_to_memid_pair_fifo(memid_pair: OrderedDict, key: str, values: List[str], max_capacity: int = 10000) -> OrderedDict:
        if key not in memid_pair:
            if len(memid_pair) >= max_capacity:
                memid_pair.pop(next(iter(memid_pair)))
            memid_pair[key] = []
        memid_pair[key].extend(values)
        memid_pair.move_to_end(key)
        return memid_pair

    def _log_token_usage(self, epoch_num: int, mini_batch: Optional[int] = None) -> None:
        try:
            if not hasattr(self.llm_provider, "get_token_usage"):
                return
            llm_u = self.llm_provider.get_token_usage()
            emb_u = self.embedding_provider.get_token_usage() if hasattr(self.embedding_provider, "get_token_usage") else {}
            ctx = f"Epoch {epoch_num}" + (f" MB {mini_batch}" if mini_batch else "")
            logger.info(f"=== Tokens after {ctx}: LLM={llm_u.get('total_tokens',0)}, Emb={emb_u.get('total_tokens',0)} ===")
            if self.writer and mini_batch is None:
                self.writer.add_scalar("Token_Usage/LLM_Total", llm_u.get("total_tokens", 0), epoch_num)
        except Exception:
            pass

    def _analyze_and_report_results(self) -> None:
        if not self.results_log:
            return
        logger.info("\n" + "#" * 20 + " FINAL RESULTS " + "#" * 20)
        df = pd.DataFrame(self.results_log)
        if "mode" not in df.columns:
            df["mode"] = "train"
        train_df = df[df["mode"].isin({"train", "test"})]
        if not train_df.empty:
            logger.info(f"Overall SR: {train_df['success'].mean():.2%}")
            epoch_perf = train_df.groupby("epoch").agg(success_rate=("success", "mean")).reset_index()
            print(epoch_perf.to_string(index=False, formatters={"success_rate": "{:.2%}".format}))
        eval_df = df[~df["mode"].isin({"train", "test"})]
        if not eval_df.empty:
            print(eval_df.pivot_table(index="after_epoch", columns="mode", values="success").to_string(float_format="{:.2%}".format))
        csv_path = self.root / "logs" / f"mmmu_results_{self.exp_name}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
        csv_path.parent.mkdir(exist_ok=True)
        df.to_csv(csv_path, index=False)
        logger.info(f"Results: {csv_path}")

    # ================================================================= run()

    def run(self, num_episodes: int = 0) -> None:
        logger.info(f"Starting MMMU Pro experiment (variant={self.mmmu_variant})...")
        logger.info(f"Train: {len(self.train_indices)}, Valid: {len(self._valid_lookup)}, Epochs: {self.num_epochs}")
        logger.info(f"Algorithm: {self.algorithm}, Options: {self.num_options}")

        if self.start_epoch == 0 and self.val_before_train and self._valid_lookup:
            self._evaluate(self._valid_lookup, "Validation", 0)
        elif self.start_epoch > 0:
            logger.info(f"Skipping initial validation (resuming from epoch {self.start_epoch})")

        memid_pair: OrderedDict = OrderedDict()
        self.memory_service.set_memid_pair(memid_pair)

        if self.start_epoch > 0:
            metrics_dir = self._resume_checkpoint_path if self._resume_checkpoint_path else os.path.join(str(self.ck_dir), "snapshot", str(self.start_epoch))
            if os.path.isdir(metrics_dir):
                self._load_runner_metrics(metrics_dir)

        for epoch_idx in range(self.start_epoch, len(self.epoch_splits)):
            epoch_num = epoch_idx + 1
            epoch_keys = self.epoch_splits[epoch_idx]
            self.memory_service.set_epoch_info(epoch_idx, self.num_epochs)
            logger.info("\n" + "#" * 20 + f" STARTING EPOCH {epoch_num}/{self.num_epochs}" + "#" * 20)

            num_mb = int(np.ceil(len(epoch_keys) / self.batch_size))
            epoch_mbs = [epoch_keys[i * self.batch_size:(i + 1) * self.batch_size] for i in range(num_mb)]
            logger.info(f"{len(epoch_keys)} samples, {len(epoch_mbs)} mini-batches")

            epoch_trajs: List[Dict[str, Any]] = []
            epoch_td_sq, epoch_td_cnt = 0.0, 0
            deferred_successes: list = []
            deferred_retrieved_ids: list = []
            epoch_memq_edges: list = []

            for mb_idx, mb_keys in enumerate(tqdm(epoch_mbs, desc=f"Epoch {epoch_num}")):
                logger.info(f"Mini-batch {mb_idx+1}/{len(epoch_mbs)}...")
                collected = self._sample_from_indices(mb_keys)
                if not collected:
                    continue
                epoch_trajs.extend(collected)

                task_descs = [t["task_description"] for t in collected]
                trajectories = [t["trajectory"] for t in collected]
                successes = [t["success"] for t in collected]
                ret_ids = [[m["memory_id"] for ml in t["retrieved_mems"].values() for m in ml if "memory_id" in m] for t in collected]
                ret_queries = [t["retrieved_queries"] for t in collected]

                if self.algorithm.lower() in ("memrl", "memq"):
                    if self.memrl_update_mode == "batch":
                        upd = self.memory_service.update_values(successes, ret_ids)
                        logger.info(f"[RL] Batch Q-update: {len(upd)} memories")
                        self.memory_service._update_q_max()
                    elif self.memrl_update_mode == "epoch":
                        deferred_successes.extend(successes)
                        deferred_retrieved_ids.extend(ret_ids)

                if self.algorithm.lower() == "memq":
                    self.memory_service.decay_traces()
                    self.memory_service.record_retrieval_traces(ret_ids)
                    for ti, t in enumerate(collected):
                        r = self.rl_config.success_reward if t["success"] else self.rl_config.failure_reward
                        epoch_memq_edges.append({"reward": r, "retrieved_ids": ret_ids[ti] if ti < len(ret_ids) else [], "new_mem_id": None})

                m2s = getattr(self.memory_service, "_mem2skill_config", None)
                if m2s and getattr(m2s, "enabled", False):
                    self.memory_service.track_co_retrieval(ret_ids, successes)
                    self.memory_service.track_skill_retrievals([[s["skill_id"] for s in t.get("selected_skills", [])] for t in collected], successes)

                metas = [{
                    "source_benchmark": "mmmu_pro", "mmmu_variant": self.mmmu_variant,
                    "phase": "train", "epoch": epoch_num,
                    "sample_index": t["sample_index"], "task_id": t["sample_index"],
                    "subject": t.get("subject", ""), "success": t["success"],
                    "image_ids": t.get("image_ids", []),
                    "q_value": float(self.rl_config.q_init_pos if t["success"] else self.rl_config.q_init_neg),
                    "q_visits": 0, "q_updated_at": datetime.now().isoformat(),
                    "last_used_at": datetime.now().isoformat(), "reward_ma": 0.0,
                } for t in collected]

                # Build images_list from trajectory image_ids
                traj_images_list = [
                    self._fetch_images_by_ids(t.get("image_ids", []))
                    for t in collected
                ]
                result_vis = self.memory_service.add_memories(
                    task_descriptions=task_descs, trajectories=trajectories, successes=successes,
                    retrieved_memory_queries=ret_queries, retrieved_memory_ids_list=ret_ids, metadatas=metas,
                    images_list=traj_images_list,
                )

                for i, (_, mid) in enumerate(result_vis):
                    if mid and ret_ids[i]:
                        self._add_to_memid_pair_fifo(memid_pair, mid, ret_ids[i])

                if self.algorithm.lower() == "memq" and epoch_memq_edges:
                    off = len(epoch_memq_edges) - len(result_vis)
                    for i, (_, mid) in enumerate(result_vis):
                        if mid and 0 <= off + i < len(epoch_memq_edges):
                            epoch_memq_edges[off + i]["new_mem_id"] = mid

                if self.algorithm.lower() == "memq" and self.memq_update_mode == "batch":
                    if epoch_memq_edges:
                        sq, cnt = self.memory_service.compute_bellman_td_and_accumulate(epoch_memq_edges, memid_pair)
                        epoch_td_sq += sq; epoch_td_cnt += cnt
                        epoch_memq_edges.clear()
                    self.memory_service.flush_memq_updates()
                    self.memory_service._update_q_max()
                    self.memory_service.reset_traces(keep_eligibility=True)

                logger.info(f"Mini-batch {mb_idx+1} complete.")

            # Epoch post-processing
            if epoch_trajs:
                sr = sum(t["success"] for t in epoch_trajs) / len(epoch_trajs)
                logger.info(f"Epoch {epoch_num}: SR={sr:.2%}")
                self.writer.add_scalar("Train/Epoch_Success_Rate", sr, epoch_num)
                self.writer.add_scalar("Train/alpha", self.memory_service.get_alpha(), epoch_num)
                for t in epoch_trajs:
                    self.results_log.append({"epoch": epoch_num, "mode": self.mode, "success": t["success"], "steps": 1})
                self._update_cum_success(epoch_trajs)
                cum = self._current_cum_acc()
                logger.info(f"Cumulative: {cum:.2%}")
                self.writer.add_scalar("Train/Cumulative_Success_Rate", cum, epoch_num)

            if self.algorithm.lower() in ("memrl", "memq") and self.memrl_update_mode == "epoch" and deferred_successes:
                upd = self.memory_service.update_values(deferred_successes, deferred_retrieved_ids)
                logger.info(f"[RL] Epoch-end Q-update: {len(upd)} memories ({len(deferred_successes)} deferred)")
                self.memory_service._update_q_max()

            if self.algorithm.lower() == "memq" and self.memq_update_mode == "epoch":
                if epoch_memq_edges:
                    sq, cnt = self.memory_service.compute_bellman_td_and_accumulate(epoch_memq_edges, memid_pair)
                    epoch_td_sq += sq; epoch_td_cnt += cnt
                self.memory_service.flush_memq_updates()
                self.memory_service.reset_traces(keep_eligibility=True)
                self.memory_service._update_q_max()

            if epoch_td_cnt > 0:
                self.writer.add_scalar("Train/TD_Error", epoch_td_sq / epoch_td_cnt, epoch_num)

            m2s = getattr(self.memory_service, "_mem2skill_config", None)
            if m2s and getattr(m2s, "enabled", False):
                self.memory_service.consolidate_skills(epoch=epoch_num)
                self.memory_service.save_mem2skill_report(str(self.ck_dir), epoch=epoch_num)

            ckpt = self.memory_service.save_checkpoint_snapshot(self.ck_dir, ckpt_id=epoch_num)
            logger.info(f"Checkpoint: {ckpt}")
            self._save_runner_metrics(os.path.join(str(self.ck_dir), "snapshot", str(epoch_num)))
            self._log_token_usage(epoch_num)

            if self.mode != "test" and self.valid_interval > 0 and epoch_num % self.valid_interval == 0:
                if self._valid_lookup:
                    self._evaluate(self._valid_lookup, "Validation", epoch_num)

        self._analyze_and_report_results()
        self.writer.close()
        logger.info("MMMU Pro experiment complete.")
