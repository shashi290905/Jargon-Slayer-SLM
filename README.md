
# 🧵 Jargon Slayer SLM
### Hinglish Textile Business Message Understanding

Jargon Slayer SLM is a fine-tuned Small Language Model designed to understand Hinglish customer messages in the textile business domain and convert unstructured messages into structured JSON data.

The project uses Qwen2.5-1.5B-Instruct fine-tuned with LoRA (Low-Rank Adaptation) to identify important information from customer messages.

---

## 1. Problem Statement

Textile businesses receive customer enquiries through informal Hinglish messages.

These messages often contain information about fabric types, quantities, units, colours, prices, orders and delivery enquiries.

Manually understanding and categorizing these messages can be time-consuming.

Jargon Slayer SLM addresses this problem by automatically extracting structured information from Hinglish customer messages.

## 2. Project Objectives

- Understand Hinglish textile customer messages.
- Identify textile product information.
- Extract quantities, units and colours.
- Classify customer intent.
- Generate structured JSON output.
- Provide an easy-to-use interface for message processing.

## 3. Extracted Information

The model extracts five fields:

| Field | Description |
|---|---|
| item | Textile material |
| quantity | Requested quantity |
| unit | Measurement unit |
| color | Fabric colour |
| intent | Customer's intention |

### Supported Categories

**Items**
- Cotton
- Poly Cotton
- Polyester
- Silk
- Linen

**Units**
- Meter
- KG
- Roll

**Colours**
- Blue
- Red
- Black
- White
- Green

**Intents**
- price_check
- order
- availability_check
- delivery_enquiry
- general_enquiry

Missing information is represented as `null`.

## 4. Example

**Input:**

```text
Mujhe 50 meter red cotton chahiye
```

**Output:**

```json
{
  "item": "cotton",
  "quantity": 50,
  "unit": "meter",
  "color": "red",
  "intent": "order"
}
```

## 5. Technology Stack

| Component | Technology |
|---|---|
| Base Model | Qwen2.5-1.5B-Instruct |
| Fine-Tuning | LoRA |
| Framework | PyTorch |
| Model Libraries | Transformers, PEFT |
| Programming Language | Python |
| Frontend | Streamlit |
| Development Environment | Google Colab |
| Model Storage | Google Drive |

## 6. Model Architecture

The project follows this workflow:

1. Customer enters a Hinglish message.
2. The system prepares the message using the saved system prompt.
3. The fine-tuned Qwen model processes the message.
4. The model extracts the required fields.
5. The output is parsed into JSON.
6. The Streamlit interface displays the extracted information.
7. The user can save the JSON output to Google Drive.

## 7. Fine-Tuning Approach

The base model used is:

`Qwen/Qwen2.5-1.5B-Instruct`

LoRA was used to fine-tune the model efficiently without updating all the original model parameters.

The final V3 training dataset contains 195 examples.

The project uses:
- Supervised fine-tuning
- LoRA adapters
- Training and validation datasets
- Targeted examples for improving price-related message understanding

The final adapter is stored in the `Model_V3` directory.

## 8. Evaluation Results

The final V3 model was evaluated on a controlled set of 50 manually authored test messages.

| Metric | V3 Result |
|---|---:|
| Exact Match Accuracy | 100% |
| Item Accuracy | 100% |
| Quantity Accuracy | 100% |
| Unit Accuracy | 100% |
| Colour Accuracy | 100% |
| Intent Accuracy | 100% |

V3 achieved 100% exact match on this particular 50-message evaluation set.

**Evaluation limitation:** These results represent a controlled, manually authored test set and do not establish 100% performance on real-world customer messages. Further evaluation on larger, independently collected datasets is required.

## 9. Project Structure

```text
Jargon_Slayer_SLM_Submission/
│
├── Dataset/
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── test.jsonl
│
├── Model_V3/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── chat_template.jinja
│
├── Evaluation_Results/
│   ├── prediction_comparison.csv
│   ├── v2_results.csv
│   ├── v3_results.csv
│   ├── intent_comparison.csv
│   └── accuracy_comparison.csv
│
├── Notebooks/
│   └── Jargon_Slayer_SLM.ipynb
│
├── app.py
├── inference.py
├── system_prompt.txt
├── requirements.txt
└── README.md
```

## 10. Installation

Clone the repository:

```bash
git clone https://github.com/shashi290905/Jargon-Slayer-SLM.git
cd Jargon-Slayer-SLM
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

The base model is downloaded from Hugging Face when it is first loaded.

The trained LoRA adapter and system prompt must be available in their respective directories.

## 11. Running the Application

Run the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

Enter a Hinglish textile customer message and click **Extract Information**.

The application displays the extracted fields and JSON output.

Users can also save prediction results to the `Evaluation_Results` directory.

### Hardware

The application supports CPU inference. GPU acceleration can be used when a compatible GPU is available.

## 12. Future Enhancements

- Expand the dataset with real-world textile customer messages.
- Support additional textile products and regional Hinglish variations.
- Improve handling of multiple products in one message.
- Evaluate the model on larger independent datasets.
- Integrate with textile business CRM systems.
- Develop API-based integration for business applications.

## 13. Conclusion

Jargon Slayer SLM demonstrates how a fine-tuned small language model can convert informal Hinglish textile business messages into structured information.

The project combines domain-specific data, LoRA fine-tuning, structured JSON generation and a Streamlit interface to provide a practical message-understanding prototype.

---

**Project:** Jargon Slayer SLM  
**Base Model:** Qwen2.5-1.5B-Instruct  
**Fine-Tuning:** LoRA  
**Interface:** Streamlit
