import 'dotenv/config';
import express from 'express';
import { Chroma } from '@langchain/community/vectorstores/chroma';
import { OllamaEmbeddings, Ollama } from '@langchain/ollama';
import { ChatPromptTemplate } from '@langchain/core/prompts';
import { createStuffDocumentsChain } from 'langchain/chains/combine_documents';
import { createRetrievalChain } from 'langchain/chains/retrieval';

async function start() {
  const app = express();
  app.use(express.json());

  // 1) Embeddings + vector store
  const embeddings = new OllamaEmbeddings({
    model: 'llama3',
    baseUrl: 'http://localhost:11434',
  });
  const vectorStore = new Chroma(embeddings, { collectionName: 'my_docs' });
  const retriever = vectorStore.asRetriever({ k: 4 });

  // 2) LLM (LLaMA 3 via Ollama)
  const llm = new Ollama({
    model: 'llama3',
    baseUrl: 'http://localhost:11434',
  });

  // 3) Prompt
  const prompt = ChatPromptTemplate.fromTemplate(`
You are a helpful assistant. 
Use the following context to answer the question. 
If you don't know, say "I don't know".

Context:
{context}

Question:
{input}
`);

  // 4) Retrieval chain
  const combineDocsChain = await createStuffDocumentsChain({ llm, prompt });
  const retrievalChain = await createRetrievalChain({ retriever, combineDocsChain });

  app.post('/query', async (req, res) => {
    try {
      const { question } = req.body;
      if (!question) return res.status(400).json({ error: 'question required' });

      const out = await retrievalChain.invoke({ input: question });
      res.json(out);
    } catch (err) {
      console.error(err);
      res.status(500).json({ error: 'internal error' });
    }
  });

  app.listen(3000, () => console.log('🚀 Server running at http://localhost:3000'));
}

start().catch(console.error);
