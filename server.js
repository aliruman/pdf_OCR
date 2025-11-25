import express from "express";
import bodyParser from "body-parser";
import multer from "multer";
import fs from "fs/promises";
import path from "path";
import { fileURLToPath } from "url";
import pdf from "pdf-parse";
import Tesseract from "tesseract.js";
import { execSync } from "child_process";
import { OpenAI } from "openai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const upload = multer({ dest: "uploads/" });
app.use(bodyParser.json());
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const hfClient = new OpenAI({
  baseURL: "https://router.huggingface.co/v1",
  apiKey: process.env.HF_TOKEN,
});


const simplifyAndExtractDeeds = async (textChunk) => {
  try {
    const completion = await hfClient.chat.completions.create({
      model: "openai/gpt-oss-20b:fireworks-ai",
      messages: [
        {
          role: "system",
          content: `
You are a highly precise legal summarizer. Your task is to:
1. Ignore all OCR noise, irrelevant context, or extra details.
2. Extract **only rights, covenants, obligations, and limitations** that the lease or deed imposes.
3. Present results in a **structured JSON format** like:

{
  "section": "6.3",
  "summary": "Lessee cannot require covenants to be enforced on adjoining properties."
}

Do NOT include any text that is unrelated.
`,
        },
        {
          role: "user",
          content: textChunk,
        },
      ],
      temperature: 0.2, // lower temp for deterministic output
    });

    return completion.choices?.[0]?.message?.content || "";
  } catch (err) {
    console.error("⚠️ Hugging Face request failed:", err.message);
    return "[Error processing this chunk]";
  }
};



// ------------------------------------------------------------
// 📄 PDF + OCR HANDLING (page-wise)
// ------------------------------------------------------------
const extractOCRPages = async (pdfPath, outputDir) => {
  await fs.mkdir(outputDir, { recursive: true });
  const popplerPath = `"D:\\Release-25.07.0-0\\poppler-25.07.0\\Library\\bin\\pdftoppm.exe"`;

  try {
    execSync(`${popplerPath} -png "${pdfPath}" "${path.join(outputDir, "page")}"`, {
      stdio: "inherit",
    });
  } catch (err) {
    console.error("❌ Poppler conversion failed:", err.message);
    return [];
  }

  let images = [];
  try {
    images = (await fs.readdir(outputDir))
      .filter((f) => f.endsWith(".png"))
      .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  } catch (err) {
    console.warn("⚠️ No images found for OCR:", err.message);
    return [];
  }

  const pages = [];

  console.log(`🧠 Performing OCR on ${images.length} page(s)...`);
  for (let i = 0; i < images.length; i++) {
    const image = images[i];
    const imgPath = path.join(outputDir, image);
    const pageNumber = i + 1;

    try {
      const { data } = await Tesseract.recognize(imgPath, "eng", {
        logger: (m) => process.stdout.write("."),
      });
      pages.push({ pageNumber, text: data.text.trim() });
    } catch (err) {
      console.error(`⚠️ OCR failed for ${image}:`, err.message);
      pages.push({ pageNumber, text: "" });
    }
  }

  return pages;
};



// ------------------------------------------------------------
// 🚀 /extract endpoint
// ------------------------------------------------------------
app.post("/extract", upload.single("file"), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: "No file uploaded" });

  const pdfPath = req.file.path;
  const sessionDir = path.join("uploads", `session_${Date.now()}`);

  try {
    console.log(`📄 Processing PDF: ${pdfPath}`);
    const pdfBuffer = await fs.readFile(pdfPath);

    // Parse PDF text
    const parsed = await pdf(pdfBuffer);
    const parsedPages = (parsed.text || "").split(/\f/g).map((t, i) => ({
      pageNumber: i + 1,
      text: t.replace(/\s+/g, " ").trim(),
    }));

    // Perform OCR
    const ocrPages = await extractOCRPages(pdfPath, sessionDir);

    // Merge parsed PDF text + OCR text page-wise
    const allPages = parsedPages.map((p) => {
      const ocr = ocrPages.find((o) => o.pageNumber === p.pageNumber);
      return {
        pageNumber: p.pageNumber,
        text: `${p.text || ""}\n\n${ocr ? ocr.text : ""}`.trim(),
      };
    });

    // Include any OCR-only pages that PDF parser missed
    ocrPages.forEach((o) => {
      if (!allPages.find((p) => p.pageNumber === o.pageNumber)) {
        allPages.push({ pageNumber: o.pageNumber, text: o.text });
        //simplifyAndExtractDeeds(o.text);
      }
    });

    // Sort by page number
    allPages.sort((a, b) => a.pageNumber - b.pageNumber);
    const processedPages = [];
for (const page of allPages) {
  const simplifiedText = await simplifyAndExtractDeeds(page.text);
  processedPages.push({
    pageNumber: page.pageNumber,
    originalText: page.text,
    simplifiedText,
  });
}

console.log(`✅ Processed ${processedPages.length} page(s)`);

res.json({
  totalPages: processedPages.length,
  pages: processedPages,
});


  } catch (err) {
    console.error("❌ Error processing PDF:", err);
    res.status(500).json({ error: "Failed to process PDF", details: err.message });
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

app.get("/", (req, res) => {
  res.sendFile(path.join(__dirname, "public", "index.html"));
});


app.listen(3000, () => console.log("🚀 Server running at http://localhost:3000"));
