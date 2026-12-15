## Menu Understanding Sample Application

This sample demonstrates an application that can understand a restaurant menu and answer relevant questions about the items on the menu.

There are 5 iterations of this sample application, growing in complexity and demonstrating utilization of many different Genkit features.

To test each one out, open the Developer UI and exercise the prompts and flows. Every flow input has a default, so each one runs with one click; each step also contains one or more `example.json` files with other inputs.

### Prerequisites

This example uses the Gemini Developer API (`googleGenAI`) for language models and embeddings. Set `GEMINI_API_KEY`.

### Prompts and Flows

1. This step shows how to define prompts in code that can accept user input to their templates.
2. This step illustrates how to wrap your llm calls and other application code into flows with strong input and output schemas.
   It also adds an example of tool usage to load the menu from a data file.
3. This step adds session history and supports a multi-turn chat with the model.
4. This step ingests the menu items into a vector database and uses retrieval to include releveant menu items in the prompt.
5. This step illustrates how to combine models with different modalities. It uses a vision model to ingest the menu items from a photograph.
