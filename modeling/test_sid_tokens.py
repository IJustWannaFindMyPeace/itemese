import unittest

from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from modeling.sid_tokens import register


class RegistrationTests(unittest.TestCase):
    def test_reuse_and_resize(self):
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(
            models.WordLevel({"<unk>": 0}, unk_token="<unk>")), unk_token="<unk>")
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=2, hidden_size=8,
            intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, tie_word_embeddings=True))
        original = model.get_input_embeddings().weight.detach().clone()
        index = {"0": ["<a_2>", "<b_1>", "<c_0>"]}
        self.assertEqual(register(model, tokenizer, index), dict(added=3, reused=1, rows=4))
        self.assertTrue(original.equal(model.get_input_embeddings().weight[:2]))
        with self.assertRaises(ValueError):
            register(model, tokenizer, index)
