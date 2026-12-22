from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "projecte-aina/Plume32k"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

src_lang_code = "en_Latn"
tgt_lang_code = "it_Latn"
sentence = '"Hello, how are you?"'
prompt = "<s> [{}] {} \n[{}]".format(src_lang_code, sentence, tgt_lang_code)
input_ids = tokenizer(prompt, return_tensors="pt").input_ids
output_ids = model.generate(input_ids, max_length=200, num_beams=5)
input_length = input_ids.shape[1]
generated_text = tokenizer.decode(output_ids[0, input_length:], skip_special_tokens=True).strip()
