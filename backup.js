import express from "express";
import bodyParser from "body-parser";
import multer from "multer";
import fs from "fs/promises";
import path from "path";
import pdf from "pdf-parse";
import Tesseract from "tesseract.js";
import { execSync } from "child_process";
import { OpenAI } from "openai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const upload = multer({ dest: "uploads/" });
app.use(bodyParser.json());

// Initialize Hugging Face client (OpenAI-compatible)
const hfClient = new OpenAI({
  baseURL: "https://router.huggingface.co/v1",
  apiKey: process.env.HF_TOKEN,
});

// Utility: split long text into manageable chunks
const chunkText = (text, size = 2000) => {
  const chunks = [];
  for (let i = 0; i < text.length; i += size) {
    chunks.push(text.slice(i, i + size));
  }
  return chunks;
};

// OCR extraction using Poppler + Tesseract
const extractOCRText = async (pdfPath, outputDir) => {
  await fs.mkdir(outputDir, { recursive: true });
  const popplerPath = `"D:\\Release-25.07.0-0\\poppler-25.07.0\\Library\\bin\\pdftoppm.exe"`;

  execSync(`${popplerPath} -png "${pdfPath}" "${path.join(outputDir, "page")}"`, {
    stdio: "inherit",
  });

  const images = (await fs.readdir(outputDir)).filter(f => f.endsWith(".png"));
  let allText = "";

  console.log(`🧠 Performing OCR on ${images.length} page(s)...`);

  for (const image of images) {
    const imgPath = path.join(outputDir, image);
    try {
      const { data } = await Tesseract.recognize(imgPath, "eng", {
        logger: m => process.stdout.write("."),
      });
      allText += `\n\n--- Page: ${image} ---\n${data.text}`;
    } catch (err) {
      console.error(`⚠️ OCR failed for ${image}:`, err.message);
    }
  }

  return allText;
};

// 🧩 Keyword-based filter before sending to LLM
const filterDeedChunks = (chunks) => {
  const deedKeywords = [
    "together with",
    "excepting and reserving",
    "covenant",
    // "rights",
    // "obligation",
    // "deed",
    // "title",
    // "possession",
    // "grantor",
    // "grantee",
    // "property",
    // "transfer",
    // "agreement",
    // "ownership",
  ];

  const filtered = chunks.filter(chunk =>
    deedKeywords.some(kw => chunk.toLowerCase().includes(kw))
  );

  console.log(`🔍 Filtered ${filtered.length}/${chunks.length} chunks as relevant to deeds.`);
  return filtered;
};

// Hugging Face text simplification + deed extraction
const simplifyAndExtractDeeds = async (textChunk) => {
  try {
    const completion = await hfClient.chat.completions.create({
      model: "openai/gpt-oss-20b:fireworks-ai",
      messages: [
        {
          role: "system",
          content:
            "You are an expert document summarizer. Simplify the given text and extract only the important 'deed', 'rights', 'covenant', or property-related information clearly.",
        },
        {
          role: "user",
          content: textChunk,
        },
      ],
      temperature: 0.3,
    });

    return completion.choices?.[0]?.message?.content || "";
  } catch (err) {
    console.error("⚠️ Hugging Face request failed:", err.message);
    return "[Error processing this chunk]";
  }
};

// Main endpoint
app.post("/extract", upload.single("file"), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: "No file uploaded" });

  const pdfPath = req.file.path;
  const sessionDir = path.join("uploads", `session_${Date.now()}`);

  try {
    console.log(`📄 Processing: ${pdfPath}`);
    const pdfBuffer = await fs.readFile(pdfPath);

    // Step 1: Extract embedded digital text
    const parsed = await pdf(pdfBuffer);
    const parsedText = parsed.text.replace(/\s+/g, " ").trim();

    // Step 2: OCR fallback for scanned pages
    const ocrText = await extractOCRText(pdfPath, sessionDir);

    // Step 3: Combine both
    const fullText = `${parsedText}\n\n${ocrText}`.trim();
    const chunks = chunkText(fullText);
    console.log(`✅ Extracted ${chunks.length} text chunk(s)`);

    // Step 4: Filter relevant chunks (saves tokens)
    const filteredChunks = filterDeedChunks(chunks);

    // Step 5: Simplify and extract deeds for each filtered chunk
    const processedChunks = [];
    for (const chunk of filteredChunks) {
      const simplified = await simplifyAndExtractDeeds(chunk);
      processedChunks.push({
        original: chunk,
        simplified,
      });
    }

    res.json({
      totalChunks: chunks.length,
      filteredChunks: filteredChunks.length,
      processedChunks,
    });
  } catch (err) {
    console.error("❌ Error processing PDF:", err);
    res.status(500).json({ error: "Failed to process PDF" });
  } finally {
    try {
      await fs.unlink(pdfPath);
      await fs.rm(sessionDir, { recursive: true, force: true });
      console.log("🧹 Cleanup complete.");
    } catch (cleanupErr) {
      console.warn("⚠️ Cleanup warning:", cleanupErr.message);
    }
  }
});

app.listen(3000, () => console.log("🚀 Server running at http://localhost:3000"));
