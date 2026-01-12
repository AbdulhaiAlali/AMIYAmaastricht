"""
This is the primary file to run the AL-QASIDA evaluation.
See README for example commands.
"""

import numpy as np
import pandas as pd 
import torch
from tqdm import tqdm 
from transformers import(
    AutoTokenizer, 
    AutoModelForCausalLM, 
    AutoModelForSequenceClassification,
    pipeline 
) 
from evaluate import load
import torch
import numpy as np
import evaluate

import fasttext
from huggingface_hub import hf_hub_download
from sacrebleu.metrics import BLEU, CHRF

import os, glob, argparse, json
import pickle as pkl 
import pdb  
from typing import List

from tokens import HF_TOKEN
import jais 
from data_organizers import InDataOrganizer, OutDataOrganizer
from maps import (
    DIALECTS, 
    COUNTRY2DIALECT, 
    DIALECT2COUNTRY, 
    COUNTRY2MACRO_DIALECT, 
    MICROLANGUAGE_MAP, 
    TASK2DIALECTS
)

SUPPORTED_MODELS = ["jais", "acegpt", "silma", "llama", "llama-base"]
MOD2HF_NAME = {
    "jais": "core42/jais-13b",
    "silma": "silma-ai/SILMA-9B-Instruct-v1.0",
    "acegpt": "FreedomIntelligence/AceGPT-7B-chat",
    "llama": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "llama-base": "meta-llama/Meta-Llama-3.1-8B", 
    "aldi": "AMR-KELEG/Sentence-ALDi", 
    "nadi": "AMR-KELEG/NADI2024-baseline",
    "llama_with_adapter": "llama_with_adapter",

} 
TASK2ABBREV = {
    "monolingual": "mono",
    "crosslingual": "xling",
    "mt": "bi"
}
NSHOT2JSON = {
    5: "5shot_prefixes.json"
}
TASK2NSHOT_SUFFIX = {
    "monolingual": "\nA: "
}
GENERATION_LIMIT = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

fT_model_path = hf_hub_download(
    repo_id="facebook/fasttext-language-identification", 
    filename="model.bin"
)
print(f"fastText model stored in {fT_model_path}")

def _sacre_bleu_score(labels, generations, scorer):
    hyps, refs = [], [[]]
    for l, g in zip(labels, generations):
        l, g = l.strip(), g.strip()
        refs[0].append(l)
        hyps.append(g)

    if hyps == [] and refs == [[]]:
        return None
    return scorer.corpus_score(hyps, refs)

def spbleu_corpus_score(labels: List[str], generations: List[str]):
    """SentencePiece BLEU score, as implemented in sacrebleu."""
    spbleu = BLEU(tokenize="flores200")
    result = _sacre_bleu_score(labels, generations, spbleu)
    return {"SpBLEU_corpus_score": result.score / 100 if result else None}

def chrf_corpus_score(labels: List[str], generations: List[str]):
    """chrF2 score, as implemented in sacrebleu."""
    chrf = CHRF()
    result = _sacre_bleu_score(labels, generations, chrf)
    return {"ChrF_corpus_score": result.score / 100 if result else None}

class BaseEvaluator():
    def __init__(self, llm_type, dialect, target_lang='ara', config=None):

        self.config = config 
        self.llm_type = llm_type 
        self.chrf = CHRF(word_order=2)


        if self.config:
            self.hf_model_id = self.config['hf_name']
        else:
            self.hf_model_id = MOD2HF_NAME[self.llm_type]        
        self.llm, self.llm_tokenizer = self.llm_type2llm(llm_type)
        self.run_llm = self.get_run_llm(llm_type)
        self.aldi_model, self.aldi_tokenizer = self.load_aldi() 
        self.nadi_model, self.nadi_tokenizer = self.load_nadi()
        self.lid_model = self.load_lid() 
        self.dialect = dialect
        self.target_lang = target_lang 

    
    def llm_type2llm(self, llm_type): 
        load_type = llm_type  # default

        if self.config:
            load_type = self.config.get("load_model_type", "ungated-pipeline")
            if load_type == "non-pipeline":
                return self.load_non_pipeline()
            elif load_type == "ungated-pipeline":
                return self.load_ungated_pipeline()
            elif load_type == "gated-pipeline":
                return self.load_gated_pipeline()
                
        if load_type == "jais":
            return self.load_non_pipeline()
        elif load_type in ["silma", "acegpt"]:
            return self.load_ungated_pipeline(load_type)
        elif load_type.startswith("llama"):
            return self.load_gated_pipeline()
        elif load_type in ["ungated-pipeline", "gated-pipeline"]:
            # fallback for custom configs
            if load_type == "gated-pipeline":
                return self.load_gated_pipeline()
            else:
                return self.load_ungated_pipeline()
        else:
            raise NotImplementedError(
                f"{llm_type} not recognized and no config specified"
            )

        
    def get_run_llm(self, llm_type):
        # If a config is provided, always use it
        if self.config:
            load_type = self.config.get("load_model_type", "ungated-pipeline")
            if load_type in ["gated-pipeline", "ungated-pipeline"]:
                return self.run_hf_pipeline
            elif load_type == "non-pipeline":
                return self.run_non_pipeline
            else:
                raise NotImplementedError(f"Unknown load_model_type in config: {load_type}")
    
        # Otherwise, fallback to hardcoded supported models
        if llm_type == "jais":
            return self.run_non_pipeline
        # elif llm_type in ["silma", "acegpt", "llama", "llama-base", "llama_with_adapter"]:
        #     return self.run_hf_pipeline

        elif llm_type in ["silma", "acegpt", "llama", "llama-base", "llama_with_adapter"]:
            return self.run_hf_pipeline_mbrs_hybrid
            
        else:
            raise NotImplementedError(
                f"{llm_type} not in ['jais', 'acegpt', 'silma', 'llama', 'llama-base'] & no config specified"
            )




    
    def dialect2index(self, dialect):
        return DIALECTS.index(COUNTRY2DIALECT[dialect])
    
    def clean_text(self, text):
        return text.replace("\n", " ") # Add other cleaning steps here

    def get_macro_prob(self, probabilities, dialect):
        return sum([
            probabilities[i] for i in range(
                len(DIALECTS)
            ) if COUNTRY2MACRO_DIALECT[
                DIALECT2COUNTRY[DIALECTS[i]]
            ] == COUNTRY2MACRO_DIALECT[dialect]
        ])
    
    def process_lid_label(self, model_out):
        label = model_out[0][0]
        assert len(label) == 9 + 3 + 5
        assert label[0] == label[1] == label[7] == label[8] == label[-5] ==\
                '_'
        return label[9:-5]
    
    def load_aldi_nadi(self, option="aldi"): 
        # -> (model, tokenzier)
        model_name = MOD2HF_NAME[option]
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        return model, tokenizer
    
    def load_aldi(self): 
        print("Loading ALDi model...", flush=True)
        return self.load_aldi_nadi(option="aldi")
    
    def load_nadi(self):
        print("Loading NADI model...", flush=True)
        return self.load_aldi_nadi(option="nadi")
    
    def load_lid(self):
        # -> model 
        print("Loading fastText model...", flush=True)
        model = fasttext.load_model(fT_model_path) 
        return model
    
    def run_aldi(self, text): 
        # text -> dialectness 
        inputs = self.aldi_tokenizer(text, return_tensors="pt")
        outputs = self.aldi_model(**inputs)
        logits = outputs.logits
        return min(max(0, logits[0][0].item()), 1)  
    
    def run_nadi(self, text, dialect="syr"): 
        if dialect == "eng":
            return 0.0, None 
        if dialect == "msa":
            return 0.0, None 
            
        # (text, dialect) -> (prob, macro_prob) 
        logits = self.nadi_model(
            **self.nadi_tokenizer(text, return_tensors="pt")
        ).logits 
        probabilities = torch.softmax(logits, dim=1).flatten().tolist()
        
        # Calculate prob 
        dialect_idx = self.dialect2index(dialect)
        prob = probabilities[dialect_idx] 

        # Calculate macro_prob 
        macro_prob = self.get_macro_prob(probabilities, dialect)

        return prob, macro_prob 
    
    # def run_lid(self, text): 
    #     # text -> lang_id (bool-like) 
    #     label = self.process_lid_label(self.lid_model.predict(text)) 
    #     if label in MICROLANGUAGE_MAP[self.target_lang]:
    #         return 1 
    #     return 0  
    def run_lid(self, text):
        if not text:
            return 0
    
        # fastText cannot handle newlines
        text = text.replace("\n", " ").strip()
    
        try:
            label = self.process_lid_label(self.lid_model.predict(text))
        except ValueError:
            return 0
    
        return int(label in MICROLANGUAGE_MAP[self.target_lang])
        
    def load_non_pipeline(self):
        print("Loading non-pipeline model...", flush=True) 
        tokenizer = AutoTokenizer.from_pretrained(
            self.hf_model_id, 
            use_auth_token=HF_TOKEN,
            device=DEVICE
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.hf_model_id, 
            device_map={"": DEVICE}, 
            trust_remote_code=True, 
            use_auth_token=HF_TOKEN,
        ).to(torch.device(DEVICE))
        return model, tokenizer
    
    def load_ungated_pipeline(self, option="silma"): 
        print(f"Loading {option.upper()} model...", flush=True) 
        pipe = pipeline(
            "text-generation", 
            model=self.hf_model_id, 
            model_kwargs={"torch_dtype": torch.bfloat16}, 
            device=DEVICE, # HACK 
        ) 
        return pipe, None 
    
    def load_gated_pipeline(self): 
        print(f"Loading Llama-like (gated pipeline) model...", flush=True)
        pipe = pipeline(
            "text-generation", 
            model=self.hf_model_id, 
            model_kwargs={"torch_dtype": torch.bfloat16}, 
            device=DEVICE, 
            token=HF_TOKEN
        ) 
        return pipe, None  

    def run_non_pipeline(self, prompts): 
        # assert self.llm_type == "jais"
        outs = [] 
        for prompt in tqdm(prompts):
            outs.append(
                jais.get_response(
                    prompt,
                    tokenizer=self.llm_tokenizer,
                    model=self.llm
                ) 
            )
        return outs 
    
    def run_hf_pipeline(self, prompts, batch_size=50):
        is_instruct = type(prompts[0]) == list
        batch_points = [i for i in range(len(prompts)) if i % batch_size == 0]
        outs = [] 
        for batch_point in tqdm(batch_points):
            batch_prompts = prompts[batch_point: batch_point + batch_size]
            if is_instruct:
                outs_here = [
                    item[0]['generated_text'][-1][
                        'content'
                    ] for item in self.llm(
                        batch_prompts,  
                        return_full_text=False, 
                        max_new_tokens=GENERATION_LIMIT,
                        pad_token_id=self.llm.tokenizer.eos_token_id
                    )
                ]
            else:
                outs_here = [
                    item[0]['generated_text'] for item in self.llm(
                        batch_prompts, 
                        return_full_text=False, 
                        max_new_tokens=GENERATION_LIMIT,
                        pad_token_id=self.llm.tokenizer.eos_token_id
                    )
                ]
            outs += outs_here
        # clean_outs = [] 
        # for out, prompt in zip(outs, prompts):
        #     clean_out = out.strip() 
        #     if clean_out.startswith(prompt): 
        #         clean_out = clean_out[len(prompt):].strip() 
        #     clean_outs.append(clean_out) 
        return outs
    
         
    def run_aldi_mbrs(self, candidate: str, pseudo_refs: list) -> float:
        """
        Compute MBRS expected utility of a candidate using ALDi and NADI.
        
        Args:
            candidate (str): The candidate text to evaluate.
            pseudo_refs (List[str]): List of other candidates (pseudo-references).
    
        Returns:
            float: Expected ALDi utility score (prob * dialectness), averaged over pseudo_refs.
        """
    
        # If no pseudo-references, fallback to candidate alone
        if not pseudo_refs:
            prob, _ = self.run_nadi(candidate, self.dialect)
            dialectness = self.run_aldi(candidate)
            return prob * dialectness
    
        # Compute score for candidate for each pseudo-ref (average for expected utility)
        score_sum = 0.0
        for _ in pseudo_refs:
            prob, _ = self.run_nadi(candidate, self.dialect)
            dialectness = self.run_aldi(candidate)
            score = prob * dialectness
            score_sum += score
    
        expected_score = score_sum / len(pseudo_refs)
        return expected_score
    

        
        
    # def run_hf_pipeline_mbrs(
    #     self,
    #     prompts,
    #     batch_size: int = 1,
    #     num_candidates: int = 8,
    #     temperature: float = 0.7,
    #     top_p: float = 0.9,
    # ):
    #     """
    #     Improved MBRS decoding with:
    #     - stochastic candidate generation
    #     - prompt-free utility evaluation
    #     - length-normalized ALDi
    #     - reduced consensus bias
    #     """
    
    #     is_instruct = isinstance(prompts[0], list)
    #     outs = []
    
    #     model = self.llm.model
    #     tokenizer = self.llm.tokenizer
    #     device = model.device
    
    #     if tokenizer.pad_token is None:
    #         tokenizer.pad_token = tokenizer.eos_token
    
    #     for i in range(0, len(prompts), batch_size):
    #         batch_prompts = prompts[i : i + batch_size]
    
    #         if is_instruct:
    #             batch_texts = [
    #                 " ".join(m["content"] for m in p if "content" in m)
    #                 for p in batch_prompts
    #             ]
    #         else:
    #             batch_texts = batch_prompts
    
    #         inputs = tokenizer(
    #             batch_texts,
    #             return_tensors="pt",
    #             padding=True,
    #             truncation=True,
    #         ).to(device)

    #         if "token_type_ids" in inputs:
    #             del inputs["token_type_ids"]
            
                
    #         input_len = inputs["input_ids"].shape[1]
    
    #         with torch.no_grad():
    #             outputs = model.generate(
    #                 **inputs,
    #                 max_new_tokens=GENERATION_LIMIT,
    #                 do_sample=True,
    #                 temperature=temperature,
    #                 top_p=top_p,
    #                 num_return_sequences=num_candidates,
    #                 pad_token_id=tokenizer.eos_token_id,
    #             )
    
    #         outputs = outputs.view(len(batch_texts), num_candidates, -1)
    
    #         for prompt_outputs in outputs:
    #             candidates = [
    #                 tokenizer.decode(o[input_len:], skip_special_tokens=True)
    #                 for o in prompt_outputs
    #             ]
    
    #             mbr_scores = []
    #             for i, ci in enumerate(candidates):
    #                 # Use only a subset of pseudo-refs to reduce consensus bias
    #                 pseudo_refs = [
    #                     cj for j, cj in enumerate(candidates)
    #                     if j != i
    #                 ][: min(4, num_candidates - 1)]
    
    #                 raw_score = self.run_aldi_mbrs(ci, pseudo_refs)
    
    #                 # Length normalization (critical)
    #                 norm_score = raw_score / max(len(ci.split()), 1)
    #                 mbr_scores.append(norm_score)
    
    #             best_idx = int(np.argmax(mbr_scores))
    #             outs.append(candidates[best_idx])
    
    #     return outs

    # def run_aldi_mbrs(self, candidate: str) -> float:
    #     """
    #     Compute the ALDi-based score of a candidate.
        
    #     Args:
    #         candidate (str): The candidate text to evaluate.
    
    #     Returns:
    #         float: ALDi score weighted by NADI probability.
    #     """
    
    #     prob, _ = self.run_nadi(candidate, self.dialect)
    #     dialectness = self.run_aldi(candidate)
    #     return prob * dialectness    
    
    def run_hf_pipeline_mbrs(
        self,
        prompts,
        batch_size: int = 1,
        num_candidates: int = 25,
        temperature: float = 0.8,
        top_p: float = 0.92,
    ):
        """
        Simplified candidate selection:
        - Generate multiple candidates
        - Score each candidate with ALDi individually (no pseudo-refs)
        - Select the highest-scoring candidate
        """
    
        is_instruct = isinstance(prompts[0], list)
        outs = []
    
        model = self.llm.model
        tokenizer = self.llm.tokenizer
        device = model.device
    
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]
    
            if is_instruct:
                batch_texts = [
                    " ".join(m["content"] for m in p if "content" in m)
                    for p in batch_prompts
                ]
            else:
                batch_texts = batch_prompts
    
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)
    
            if "token_type_ids" in inputs:
                del inputs["token_type_ids"]
    
            input_len = inputs["input_ids"].shape[1]
    
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=GENERATION_LIMIT,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=num_candidates,
                    pad_token_id=tokenizer.eos_token_id,
                )
    
            outputs = outputs.view(len(batch_texts), num_candidates, -1)
    
            for prompt_outputs in outputs:
                candidates = [
                    tokenizer.decode(o[input_len:], skip_special_tokens=True)
                    for o in prompt_outputs
                ]
    
                # Compute ALDi for each candidate individually
                aldi_scores = [
                    self.run_aldi_mbrs(c)
                    / max(len(c.split()), 1)  # length-normalized
                    for c in candidates
                ]
    
                best_idx = int(np.argmax(aldi_scores))
                outs.append(candidates[best_idx])
    
        return outs
    

        
    def mbr_select_chrf(self, candidates):
        scores = []
    
        for i, hyp in enumerate(candidates):
            others = candidates[:i] + candidates[i + 1:]
            if not others:
                scores.append(0.0)
                continue
    
            scores.append(
                sum(
                    self.chrf.sentence_score(hyp, [ref]).score
                    for ref in others
                ) / len(others)
            )
    
        return candidates[max(range(len(scores)), key=lambda i: scores[i])]
    
    
    def run_hf_pipeline_mbrs_mt(
        self,
        sources,
        batch_size: int = 1,
        num_candidates: int = 50,
        temperature: float = 0.8,
        top_p: float = 0.92,
    ):
        """
        Proper MT MBR decoding with chrF:
        - true stochastic n-best sampling
        - per-prompt candidate pools
        - length-normalized chrF
        """
    
        outs = []
    
        model = self.llm.model
        tokenizer = self.llm.tokenizer
        device = model.device
    
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    
        for i in range(0, len(sources), batch_size):
            batch_sources = sources[i : i + batch_size]
        
            inputs = tokenizer(
                batch_sources,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)
        
            # Only keep what the model expects
            model_inputs = {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"]
            }
        
            # Store input length per batch for slicing
            input_len = model_inputs["input_ids"].shape[1]
        
            with torch.no_grad():
                outputs = model.generate(
                    **model_inputs,
                    max_new_tokens=GENERATION_LIMIT,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=num_candidates,
                    pad_token_id=tokenizer.eos_token_id,
                )
        
            # reshape: [batch, num_candidates, seq_len]
            outputs = outputs.view(len(batch_sources), num_candidates, -1)
        
            # decode using the same input_len
            for prompt_outputs in outputs:
                candidates = [
                    tokenizer.decode(o[input_len:], skip_special_tokens=True)
                    for o in prompt_outputs
                ]

    
                # MBR selection with length-normalized chrF
                scores = []
                for i, hyp in enumerate(candidates):
                    refs = candidates[:i] + candidates[i + 1:]
                    if not refs:
                        scores.append(-1e9)
                        continue
    
                    chrf_score = sum(
                        self.chrf.sentence_score(hyp, [r]).score
                        for r in refs
                    ) / len(refs)
    
                    # length normalization (critical)
                    norm_score = chrf_score / max(len(hyp.split()), 1)
                    scores.append(norm_score)
    
                best_idx = int(np.argmax(scores))
                outs.append(candidates[best_idx])
    
        return outs

    def run_hf_pipeline_mbrs_hybrid(
        self,
        sources,
        batch_size: int = 1,
        num_candidates: int = 25,
        temperature: float = 0.8,
        top_p: float = 0.92,
        alpha: float = 0.1,  # weight between ALDi utility and chrF MBR
    ):
        """
        Hybrid MBR decoding combining:
        - ALDi + NADI expected utility (linguistic/dialect-aware)
        - chrF-based MBR (semantic similarity among candidates)
        
        Args:
            sources (List[str]): prompts or source sentences.
            batch_size (int): batch size for generation.
            num_candidates (int): number of candidates per source.
            temperature (float): sampling temperature.
            top_p (float): nucleus sampling.
            alpha (float): weight for ALDi/NADI score; (1-alpha) weight for chrF.
        
        Returns:
            List[str]: selected best candidates.
        """
        outs = []
    
        model = self.llm.model
        tokenizer = self.llm.tokenizer
        device = model.device
    
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    
        for i in range(0, len(sources), batch_size):
            batch_sources = sources[i : i + batch_size]
    
            inputs = tokenizer(
                batch_sources,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)
    
            model_inputs = {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"]
            }
    
            input_len = model_inputs["input_ids"].shape[1]
    
            with torch.no_grad():
                outputs = model.generate(
                    **model_inputs,
                    max_new_tokens=GENERATION_LIMIT,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=num_candidates,
                    pad_token_id=tokenizer.eos_token_id,
                )
    
            outputs = outputs.view(len(batch_sources), num_candidates, -1)
    
            for prompt_outputs in outputs:
                candidates = [
                    tokenizer.decode(o[input_len:], skip_special_tokens=True)
                    for o in prompt_outputs
                ]
    
                combined_scores = []
                for i, ci in enumerate(candidates):
                    # pseudo-refs for ALDi MBR
                    pseudo_refs = [cj for j, cj in enumerate(candidates) if j != i][: min(4, num_candidates - 1)]
                    aldi_score = self.run_aldi_mbrs(ci, pseudo_refs)
                    norm_aldi_score = aldi_score / max(len(ci.split()), 1)
    
                    # chrF score against other candidates
                    refs = [cj for j, cj in enumerate(candidates) if j != i]
                    if refs:
                        chrf_score = sum(self.chrf.sentence_score(ci, [r]).score for r in refs) / len(refs)
                        norm_chrf_score = chrf_score / max(len(ci.split()), 1)
                    else:
                        norm_chrf_score = 0.0
    
                    # Hybrid weighted score
                    combined_score = alpha * norm_aldi_score + (1 - alpha) * norm_chrf_score
                    combined_scores.append(combined_score)
    
                best_idx = int(np.argmax(combined_scores))
                outs.append(candidates[best_idx])
    
        return outs
        
        
    def run_hf_pipeline_mbrs_mt_comet(
        self,
        sources,
        batch_size: int = 1,
        num_candidates: int = 25,
        temperature: float = 0.8,
        top_p: float = 0.92,
    ):
        """
        MBR decoding for MT using referenceless COMET-QE:
        - source + candidate only (no gold references)
        - stochastic n-best sampling
        - batched COMET scoring
        """
    
        outs = []
    
        # Load COMET metric ONCE
        comet = evaluate.load( "comet", config_name="wmt21-comet-qe-da" )
    
        model = self.llm.model
        tokenizer = self.llm.tokenizer
        device = model.device
    
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    
        for i in range(0, len(sources), batch_size):
            batch_sources = sources[i : i + batch_size]
    
            inputs = tokenizer(
                batch_sources,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)
    
            model_inputs = {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"],
            }
    
            input_len = model_inputs["input_ids"].shape[1]
    
            # --------- Generate candidates ---------
            with torch.no_grad():
                outputs = model.generate(
                    **model_inputs,
                    max_new_tokens=GENERATION_LIMIT,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=num_candidates,
                    pad_token_id=tokenizer.eos_token_id,
                )
    
            outputs = outputs.view(len(batch_sources), num_candidates, -1)
    
            # --------- MBR selection with COMET-QE ---------
            for src, prompt_outputs in zip(batch_sources, outputs):
                candidates = [
                    tokenizer.decode(o[input_len:], skip_special_tokens=True)
                    for o in prompt_outputs
                ]
    
                # Prepare batched COMET input
                comet_sources = [src] * len(candidates)
                comet_predictions = candidates
    
                comet_scores = comet.compute(
                        sources=comet_sources,
                        predictions=comet_predictions,
                        references=[""] * len(comet_predictions),
                    )["scores"]
                # Optional length normalization
                norm_scores = [
                    score / max(len(c.split()), 1)
                    for score, c in zip(comet_scores, candidates)
                ]
    
                best_idx = int(np.argmax(norm_scores))
                outs.append(candidates[best_idx])
    
        return outs
    
    
    



        
                
    def adi2_eval(self, prompts):
        all_scores = {
            "prob": [], 
            "dialectness": [], 
            "score": [], 
            "macro_score": []
        } 
        print(
            f"Running LLM for {self.dialect} {self.llm_type}...", 
            flush=True
        )

        clean_prompts = []
        for prompt in prompts:
            if isinstance(prompt, str):
                clean_prompts.append(self.clean_text(prompt))
            elif isinstance(prompt, list):
                # Assuming [{"role": "user", "content": "..."}, ...] format
                content_text = " ".join([p["content"] for p in prompt if "content" in p])
                clean_prompts.append(self.clean_text(content_text))
            else:
                raise ValueError(f"Unexpected prompt type: {type(prompt)}")
    
            
        outputs = self.run_llm(clean_prompts)
        print(
            f"Getting scores for {self.dialect} {self.llm_type}...", 
            flush=True
        )
        for output in tqdm(outputs): 
            clean_output = self.clean_text(output)
            # Check if output is in right language 
            lang_id = self.run_lid(clean_output) if clean_output else 0
            if not lang_id or self.target_lang != "ara" or self.dialect == "msa":
                for key in all_scores:
                    all_scores[key].append(0.)
                continue 
            prob, macro_prob = self.run_nadi(clean_output, self.dialect)
            dialectness = self.run_aldi(clean_output) 
            score = prob * dialectness 
            macro_score = macro_prob * dialectness 
            # Collect scores
            all_scores["prob"].append(prob)
            all_scores["dialectness"].append(dialectness) 
            all_scores["score"].append(score) 
            all_scores["macro_score"].append(macro_score) 
        # Collect averages 
        mean_score_dict = {
            key: np.mean(all_scores[key]) for key in all_scores
        }
        return mean_score_dict, outputs


class MTEvaluator(BaseEvaluator):
    def __init__(self, llm_type, mt_direction=None, **kwargs):
        self.mt_direction = mt_direction

        # TEMP placeholders; will be overwritten per direction
        dialect = None
        target_lang = "ara"

        super().__init__(
            llm_type=llm_type,
            dialect=dialect,
            target_lang=target_lang,
            **kwargs
        )

    
    def retrieve_dialect_lang_from_direction(self, mt_direction):
        dialect = mt_direction.split('-')[-1]
        target_lang = "eng" if dialect == "eng" else "ara"
        return dialect, target_lang 
    
    def __call__(self, prompts, refs):
        assert self.mt_direction is not None, "mt_direction must be set before calling MTEvaluator"
    
        self.dialect, self.target_lang = self.retrieve_dialect_lang_from_direction(
            self.mt_direction
        )
    
        mean_score_dict, hyps = self.adi2_eval(prompts)
    
        mean_score_dict.update(
            spbleu_corpus_score(labels=refs, generations=hyps)
        )
        mean_score_dict.update(
            chrf_corpus_score(labels=refs, generations=hyps)
        )
    
        return mean_score_dict, hyps
    

class LingualEvaluator(BaseEvaluator): 
    def __init__(self, llm_type, dialect=None, config=None): 
        self.config = config  # store config first
        self.llm_type = llm_type
        # Allow dialect to be None (will use later)
        self.dialect = dialect
        # Call the BaseEvaluator init only with config
        super().__init__(llm_type=llm_type, dialect=dialect, config=config)
    
    def __call__(self, prompts):
        return self.adi2_eval(prompts)


def run_evaluation(
        data_dir,
        out_pkl,
        out_dir,
        task="monolingual",
        test_bool=False,
        llms=SUPPORTED_MODELS,
        dialects=["dza", "mar", "egy", "sdn", "pse", "syr", "sau", "kwt"],
        nshot=0,
        use_config=None,
    ):

    import csv
    from sacrebleu.metrics import BLEU, CHRF

    sent_bleu = BLEU(tokenize="flores200")
    sent_chrf = CHRF(word_order=2)

    in_data_organizer = InDataOrganizer(data_dir, task=task, test=test_bool)
    prompt_organization = in_data_organizer.organize_prompts()

    if task == "mt":
        ref_organization = in_data_organizer.organize_prompts(mt_refs=True)

    output_organization = {genre: {} for genre in prompt_organization}

    # ---------------- CONFIG ----------------
    config = None
    if use_config:
        with open(use_config, "r") as f:
            config = json.load(f)

    # ---------------- NSHOT ----------------
    lang2prefix = {}
    if nshot:
        with open(NSHOT2JSON[nshot], "r") as f:
            task2lang2prefix = json.load(f)
        lang2prefix = task2lang2prefix.get(task, {})
    elif config and "prefixes" in config:
        lang2prefix = config["prefixes"]

    # ---------------- MAIN LOOP ----------------
    for llm in llms:

        if llm not in out_pkl:
            out_pkl_llm = out_pkl + "_" + llm
        else:
            out_pkl_llm = out_pkl

        hf_model_id = (
            config["hf_name"] if config and "hf_name" in config
            else MOD2HF_NAME.get(llm, llm)
        )

        is_instruct = "instruct" in hf_model_id.lower()

        # Load evaluator ONCE per LLM
        if task == "mt":
            evaluator = MTEvaluator(llm_type=llm, mt_direction=None, config=config)
        else:
            evaluator = LingualEvaluator(llm_type=llm, dialect=None, config=config)

        for genre in prompt_organization:
            dialect_intersection = [
                d for d in dialects if d in prompt_organization[genre]
            ]

            for dialect in dialect_intersection:
                print("\n" + "#" * 80)
                print(f"Running {task.upper()} | {llm} | {genre} | {dialect}")
                print("#" * 80)

                prompts = prompt_organization[genre][dialect]

                if is_instruct:
                    prompts = [[{"role": "user", "content": p}] for p in prompts]

                # Apply n-shot
                if dialect in lang2prefix:
                    prefix = lang2prefix[dialect]
                    suffix = TASK2NSHOT_SUFFIX.get(task, "")
                    prompts = [prefix + p + suffix for p in prompts]

                # ---------------- RUN ----------------
                if task == "mt":
                    evaluator.mt_direction = dialect
                    refs = ref_organization[genre][dialect]
                    mean_score_dict, outs = evaluator(prompts, refs)
                else:
                    evaluator.dialect = dialect
                    mean_score_dict, outs = evaluator(prompts)

                output_organization[genre][dialect] = mean_score_dict

                # ---------------- SAVE CSV + TXT ----------------
                human_dir = os.path.join(out_dir, genre)
                os.makedirs(human_dir, exist_ok=True)

                if task == "mt":
                    csv_path = os.path.join(
                        human_dir, f"{dialect}_{llm}_mt_outputs.csv"
                    )
                    txt_path = os.path.join(
                        human_dir, f"{dialect}_{llm}_mt_samples.txt"
                    )

                    rows = []
                    for prompt, ref, hyp in zip(prompts, refs, outs):
                        prompt_text = (
                            " ".join(p["content"] for p in prompt)
                            if isinstance(prompt, list)
                            else prompt
                        )

                        rows.append({
                            "prompt": prompt_text,
                            "reference": ref,
                            "output": hyp,
                            "sent_chrf": sent_chrf.sentence_score(hyp, [ref]).score / 100,
                            "sent_spbleu": sent_bleu.sentence_score(hyp, [ref]).score / 100,
                        })

                    with open(csv_path, "w", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(
                            f,
                            fieldnames=[
                                "prompt",
                                "reference",
                                "output",
                                "sent_chrf",
                                "sent_spbleu",
                            ],
                        )
                        writer.writeheader()
                        writer.writerows(rows)

                    with open(txt_path, "w", encoding="utf-8") as f:
                        for i, r in enumerate(rows):
                            f.write(f"PROMPT {i}:\n{r['prompt']}\n")
                            f.write(f"REFERENCE {i}:\n{r['reference']}\n")
                            f.write(f"OUTPUT {i}:\n{r['output']}\n")
                            f.write(
                                f"chrF={r['sent_chrf']:.4f}, "
                                f"SpBLEU={r['sent_spbleu']:.4f}\n"
                            )
                            f.write("-" * 80 + "\n")

                else:
                    csv_path = os.path.join(
                        human_dir, f"{dialect}_{llm}_mono_outputs.csv"
                    )

                    rows = []
                    for prompt, hyp in zip(prompts, outs):
                        prompt_text = (
                            " ".join(p["content"] for p in prompt)
                            if isinstance(prompt, list)
                            else prompt
                        )

                        prob, macro_prob = evaluator.run_nadi(hyp, dialect)
                        dialectness = evaluator.run_aldi(hyp)

                        rows.append({
                            "prompt": prompt_text,
                            "output": hyp,
                            "prob": prob,
                            "dialectness": dialectness,
                            "score": prob * dialectness,
                            "macro_score": macro_prob * dialectness,
                        })

                    with open(csv_path, "w", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(
                            f,
                            fieldnames=rows[0].keys(),
                        )
                        writer.writeheader()
                        writer.writerows(rows)

        # ---------------- REPORTS ----------------
        out_data_organizer = OutDataOrganizer(
            data_dict=output_organization,
            llm=llm,
            task=task,
            reports_dir=out_dir,
        )
        out_data_organizer.organize_data()

        del evaluator
        torch.cuda.empty_cache()


if __name__ == "__main__":

    parser = argparse.ArgumentParser() 
    parser.add_argument("--data-dir", required=True, type=str)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--cpu", action="store_true") 
    parser.add_argument("--out-dir", default="../llm_outputs", type=str)
    parser.add_argument("--task", default="monolingual", type=str)
    parser.add_argument(
        "--llm", 
        default=None, 
        # choices=SUPPORTED_MODELS
    )
    parser.add_argument(
        "--nshot", 
        type=int,
        default=0, 
        choices=[0,5]
    )
    parser.add_argument(
        "--use_config",
        type=str,
        default=None,
        help="Use for customization, e.g. output of create_config.py"
    )
    parser.add_argument(
        "--dialects",
        nargs="+",
        default=[],
        help="E.g. mar egy dza"
    )
    args = parser.parse_args()

    if args.llm in SUPPORTED_MODELS and args.use_config:
        usr_warning_response = "" 
        while usr_warning_response.lower() not in {'y', 'n'}:
            usr_warning_response = input(
                f"WARNING: You are using a default supported model {args.llm} "\
                f"but with customized settings in {args.use_config}. "\
                "Are you sure you want to proceed? (Y/n) "
            ) 
        if usr_warning_response.lower() == 'n':
            raise KeyboardInterrupt("User quit")

    if not (args.cpu or torch.cuda.is_available()):
        raise RuntimeError("Need GPU")
    
    out_pkl_dir = os.path.join(args.out_dir, "pkls")
    if not os.path.exists(out_pkl_dir):
        os.makedirs(out_pkl_dir) 
    
    if args.llm:
        llm_list = [args.llm]
        out_pkl_fn = os.path.join(out_pkl_dir, f"{args.task}_{args.llm}")
    else:
        llm_list = SUPPORTED_MODELS
        out_pkl_fn = os.path.join(out_pkl_dir, args.task)
    
    task_abbrev = TASK2ABBREV[args.task]

    dialects = args.dialects 
    if args.dialects:
        dialects = args.dialects
        for dialect in dialects:
            assert dialect in TASK2DIALECTS[args.task], \
                f"{dialect} not supported for {args.task}"
    else:
        dialects = TASK2DIALECTS[args.task] 

    run_evaluation(
        data_dir=os.path.join(args.data_dir, task_abbrev), 
        out_pkl=out_pkl_fn,
        out_dir=args.out_dir,
        task=args.task,
        llms=llm_list,
        dialects=dialects,
        test_bool=args.test,
        nshot=args.nshot,
    )



