# Byte-pair-encoding-BPE-and-morphology
# Byte-pair-encoding-BPE-and-morphology
import os
import re
import random
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np

import nltk
from nltk.corpus import brown

nltk.download('brown')
sentences = brown.sents()
texts = [' '.join(sent) for sent in sentences]

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()
trainer = BpeTrainer(vocab_size=5000, special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"])
tokenizer.train_from_iterator(texts, trainer)

input_text="""IT is a truth universally acknowledged, that a single man in possession of a good fortune must be in want of a wife.
However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed1 in the minds of the surrounding families, that he is considered as the rightful property of some one or other of their daughters.

"My dear Mr. Bennet," said his lady to him one day, "have you heard that Netherfield Park is let at last?"

Mr. Bennet replied that he had not.

"But it is," returned she; "for Mrs. Long has just been here, and she told me all about it."

Mr. Bennet made no answer.

"Do not you want to know who has taken it?" cried his wife impatiently.

"You want to tell me, and I have no objection to hearing it."

This was invitation enough.

"Why, my dear, you must know, Mrs. Long says that Netherfield is taken by a young man of large fortune from the north of England; that he came down on Monday in a chaise and four to see the place, and was so much delighted with it that he agreed with Mr. Morris immediately; that he is to take possession before Michaelmas, and some of his servants are to be in the house by the end of next week."

"What is his name?"

"Bingley."

"Is he married or single?"

"Oh! single, my dear, to be sure! A single man of large fortune; four or five thousand a year. What a fine thing for our girls!"

"How so? how can it affect them?"

"My dear Mr. Bennet," replied his wife, "how can you be so tiresome2! You must know that I am thinking of his marrying one of them."

"Is that his design in settling here?"

"Design! nonsense, how can you talk so! But it is very likely that he may fall in love with one of them, and therefore you must visit him as soon as he comes."

"I see no occasion for that. You and the girls may go, or you may send them by themselves, which perhaps will be still better; for, as you are as handsome as any of them, Mr. Bingley might like you the best of the party."

"My dear, you flatter me. I certainly have had my share of beauty, but I do not pretend to be any thing extraordinary now. When a woman has five grown up daughters, she ought to give over thinking of her own beauty."

"In such cases, a woman has not often much beauty to think of."

"But, my dear, you must indeed go and see Mr. Bingley when he comes into the neighbourhood."

"It is more than I engage for, I assure you."

"But consider your daughters. Only think what an establishment it would be for one of them. Sir William and Lady Lucas are determined3 to go, merely on that account, for in general, you know they visit no new comers. Indeed you must go, for it will be impossible for us to visit him, if you do not."

"You are over-scrupulous, surely. I dare say Mr. Bingley will be very glad to see you; and I will send a few lines by you to assure him of my hearty4 consent to his marrying which ever he chuses of the girls; though I must throw in a good word for my little Lizzy."

"I desire you will do no such thing. Lizzy is not a bit better than the others; and I am sure she is not half so handsome as Jane, nor half so good humoured as Lydia. But you are always giving her the preference."

"They have none of them much to recommend them," replied he; "they are all silly and ignorant like other girls; but Lizzy has something more of quickness than her sisters."

"Mr. Bennet, how can you abuse your own children in such way? You take delight in vexing5 me. You have no compassion6 on my poor nerves."

"You mistake me, my dear. I have a high respect for your nerves. They are my old friends. I have heard you mention them with consideration these twenty years at least."

"Ah! you do not know what I suffer."

"But I hope you will get over it, and live to see many young men of four thousand a year come into the neighbourhood."

"It will be no use to us if twenty such should come, since you will not visit them."

"Depend upon it, my dear, that when there are twenty I will visit them all."

Mr. Bennet was so odd a mixture of quick parts, sarcastic7 humour, reserve, and caprice, that the experience of three and twenty years had been insufficient8 to make his wife understand his character. Her mind was less difficult to develope. She was a woman of mean understanding, little information, and uncertain temper. When she was discontented, she fancied herself nervous. The business of her life was to get her daughters married; its solace9 was visiting and news."""

import re

input_text = input_text.lower()
input_text = re.sub(r'[^\w\s]', '', input_text)
    
encoding = tokenizer.encode(input_text)
tokens = encoding.tokens
    
print(f"text: {input_text}")
print(f"BPE: {tokens}")

!pip install morfessor
import morfessor
from collections import Counter
import re # Import re here as well, needed for generate_comparison_report

!pip install morfessor
import morfessor
from collections import Counter
import re # Import re here as well, needed for generate_comparison_report

def boundary_f1(bpe_tokens, morph_tokens):
    """F1 Score"""
    bpe_boundaries = set()
    pos = 0
    for token in bpe_tokens[:-1]:
        pos += len(token)
        bpe_boundaries.add(pos)
        morph_boundaries = set()
    pos = 0
    for token in morph_tokens[:-1]:
        pos += len(token)
        morph_boundaries.add(pos)

    if not bpe_boundaries and not morph_boundaries:
        return 1.0
    if not bpe_boundaries or not morph_boundaries:
        return 0.0
        tp = len(bpe_boundaries & morph_boundaries)
    precision = tp / len(bpe_boundaries) if bpe_boundaries else 0
    recall = tp / len(morph_boundaries) if morph_boundaries else 0

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
def generate_comparison_report(input_text, tokenizer, morfessor_model):
    """
    Comparison Report
    """
    report = []

    report.append("="*70)
    report.append("BPE vs Morfessor Comparison Result")
    report.append("="*70)
    words = re.findall(r'\b\w+\b', input_text.lower())
    unique_words = len(set(words))
    report.append(f"\n total words: {len(words)}")
    report.append(f"total vocabulary: {unique_words}")

    sample_words = list(set(words))[:200]

    total_f1 = []
    exact_matches = 0
    for word in sample_words:
        try:
            bpe_tokens = tokenizer.encode(word).tokens
            morph_tokens = morfessor_model.viterbi_segment(word)[0]

            f1 = boundary_f1(bpe_tokens, list(morph_tokens))
            total_f1.append(f1)

            if bpe_tokens == list(morph_tokens):
                exact_matches += 1
        except:
            continue
    if total_f1:
        avg_f1 = sum(total_f1) / len(total_f1)
        match_rate = exact_matches / len(total_f1)
    else:
        avg_f1 = 0
        match_rate = 0

    report.append(f"\nsample analysis（{len(total_f1)}words）:")
    report.append(f"  F1 Score: {avg_f1:.3f}")
    report.append(f"  Accuracy: {match_rate*100:.1f}%")
    report.append("\nAnalysis according to word length:")
    for length in range(4, 13):
        len_words = [w for w in sample_words if len(w) == length]
        if len_words:
            len_f1 = []
            for w in len_words:
                try:
                    bpe = tokenizer.encode(w).tokens
                    morph = morfessor_model.viterbi_segment(w)[0]
                    len_f1.append(boundary_f1(bpe, list(morph)))
                    except:
                    continue
            if len_f1:
                avg_len_f1 = sum(len_f1) / len(len_f1)
                report.append(f"  {length}word length ({len(len_f1)}): F1={avg_len_f1:.3f}")
    with open('comparison_report.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))

    print("\nreport saved as comparison_report.txt")
    return report

word_counts = Counter()
for text in corpus:
    word_counts.update(text.lower().split())

corpus_data = [(count, word) for word, count in word_counts.items() if len(word) > 1]
io = morfessor.MorfessorIO()
morfessor_model = morfessor.BaselineModel()
morfessor_model.load_data(corpus_data)
morfessor_model.train_batch()

report = generate_comparison_report(input_text, tokenizer, morfessor_model)

for line in report[:10]:
    print(line)
