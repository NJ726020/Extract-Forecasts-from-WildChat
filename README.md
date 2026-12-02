# Forecasting conversations in WildChat
 
This script searches the public [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) dataset for conversations in which people ask a chatbot to predict a future event. We used it to find example conversations for our manuscript. The examples in the manuscript were then picked by hand.
 
## Requirements
 
Python 3.9 or newer (we used 3.12).
 
```
pip install datasets==5.2.0 huggingface_hub==2.5.0 pandas==3.1.2 pyarrow==26.0.1
```
 
## Usage
 
1. Search for candidate conversations:
```
python wildchat_examples.py search --revision 7d6490e462285cf85d91eabea0f9a954fbddcd1f
```
 
2. Read `wildchat_examples/candidates.md` and pick a conversation.
3. Export it as a LaTeX table:
```
python wildchat_examples.py export --id <conversation_hash>
```
 
## Reproducibility
 
The revision above is the dataset version we used (search run on 2 December 2026). With it, the script scans the same 45,422 conversations and returns the same 50 candidates. All settings of our run are saved in `run_info.json`.
 
## Data
 
WildChat was created by Zhao et al. (2024). See the dataset page for its license and terms of use.
 
