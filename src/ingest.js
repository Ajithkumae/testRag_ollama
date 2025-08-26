import 'dotenv/config';
import path from 'path';
import { fileURLToPath } from 'url';
import { DirectoryLoader } from 'langchain/document_loaders/fs/directory';
import { TextLoader } from 'langchain/document_loaders/fs/text';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { OllamaEmbeddings } from '@langchain/ollama';
import { Chroma } from '@langchain/community/vectorstores/chroma';

// Fix __dirname
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function main() {
  // 1) Load documents
  const loader = new DirectoryLoader(path.resolve(__dirname, './data'), {
    '.txt': (p) => new TextLoader(p),
    '.md': (p) => new TextLoader(p),
  });
  const docs = await loader.load();

  // 2) Split docs
  const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 1000, chunkOverlap: 200 });
  const splitDocs = await splitter.splitDocuments(docs);

  // 3) Use Ollama for embeddings
  const embeddings = new OllamaEmbeddings({
    model: "llama3",  // make sure llama3 is pulled in Ollama
    baseUrl: "http://localhost:11434",
  });

  // 4) Save into Chroma
  const vectorStore = new Chroma(embeddings, {
    collectionName: 'my_docs',
  });

  await vectorStore.addDocuments(splitDocs);

  console.log(`✅ Ingested ${splitDocs.length} chunks into Chroma`);
}

main().catch(console.error);
