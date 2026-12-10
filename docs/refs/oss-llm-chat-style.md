# The OSS Chat Format Family Tree


```
Base LM (no chat format)
│
├─ Instruction-text era (2023)
│   ├─ Alpaca:  ### Instruction / ### Response
│   │    └─ WizardLM, Platypus, early Orca
│   └─ Vicuna/ShareGPT:  USER: ... ASSISTANT: ...
│        └─ Vicuna, Koala, early community fine-tunes
│
├─ [INST] branch  (Llama-2 → Mistral)
│   ├─ Llama 2: [INST] <<SYS>> ... <</SYS>> ... [/INST]
│   │    └─ CodeLlama, many 2023 fine-tunes
│   └─ Mistral family: [INST] ... [/INST] (+ [SYSTEM_PROMPT], [TOOL_CALLS] in newer)
│        └─ Mistral 7B, Mixtral, Nemo, Small, Devstral
│
├─ ChatML branch:  <|im_start|>role ... <|im_end|>
│   ├─ Qwen (1 → 3, QwQ, Qwen-Coder)
│   ├─ Yi, InternLM, SmolLM
│   ├─ Hermes (Nous), Dolphin, OpenHermes  (ChatML + <tool_call> JSON)
│   ├─ Phi-4 (ChatML-like)
│   ├─ Kimi K2 (ChatML-style variant)
│   └─ gpt-oss → Harmony (ChatML descendant: adds channels
│        analysis / commentary / final, developer role)
│
├─ Llama-3 header branch:  <|start_header_id|>role<|end_header_id|> ... <|eot_id|>
│   ├─ Llama 3 / 3.1 / 3.2 / 3.3  (+ <|python_tag|> for tools)
│   ├─ Llama 4  (<|header_start|> variant)
│   └─ Derivatives: Hermes 3, Nemotron, many fine-tunes
│
├─ Gemma branch:  <start_of_turn>user / model ... <end_of_turn>
│   └─ Gemma 1/2/3 (role is "model", system folded into first user turn)
│
├─ Zephyr-style role tags:  <|system|> <|user|> <|assistant|>
│   ├─ Zephyr, TinyLlama
│   ├─ Phi-3
│   └─ OLMo 2 / Tülu 3
│
├─ DeepSeek branch:  <｜User｜> ... <｜Assistant｜>  (fullwidth bars)
│   └─ V2 → V3 → R1 (adds <think>...</think>)
│
└─ Vendor-specific
    ├─ Command-R: <|START_OF_TURN_TOKEN|><|USER_TOKEN|>
    ├─ GLM: [gMASK]<sop><|user|>
    └─ Granite: <|start_of_role|>user<|end_of_role|>
```