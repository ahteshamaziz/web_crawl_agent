import dotenv from "dotenv";
dotenv.config();

import express from "express";
import axios from "axios";
import { load } from "cheerio";
import mongoose from "mongoose";
import OpenAI from "openai";
import cosineSimilarity from "cosine-similarity";
import chalk from "chalk";
import { URL } from "url";

// --- Mongo Setup ---
const MONGO_URI = process.env.MONGO_URI || "mongodb://127.0.0.1:27017/webCrawlerAgent";
await mongoose.connect(MONGO_URI);
console.log(chalk.green("✅ MongoDB connected"));

const pageSchema = new mongoose.Schema({
  url: { type: String, unique: true },
  title: String,
  text: String,
  embedding: { type: [Number], default: [] },
  crawledAt: { type: Date, default: Date.now },
});
const Page = mongoose.model("Page", pageSchema);

// --- OpenAI Setup ---
const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

// --- Helpers ---
async function getEmbedding(text) {
  const resp = await client.embeddings.create({
    model: "text-embedding-3-small",
    input: text,
  });
  return resp.data[0].embedding;
}

// --- Crawl + Save ---
const visited = new Set();
async function scrapeAndCrawl(baseUrl, depth = 1, maxDepth = 2) {
  if (visited.has(baseUrl) || depth > maxDepth) return;
  visited.add(baseUrl);

  try {
    console.log(chalk.yellow(`Scraping: ${baseUrl}`));
    const { data } = await axios.get(baseUrl);
    const $ = load(data);
    const text = $("body").text().replace(/\s+/g, " ").trim();
    const title = $("title").text().trim();

    const embedding = await getEmbedding(text.slice(0, 7000)); // avoid token limit
    await Page.updateOne(
      { url: baseUrl },
      { url: baseUrl, title, text, embedding, crawledAt: new Date() },
      { upsert: true }
    );
    console.log(chalk.green(`✅ Saved ${baseUrl}`));

    const links = new Set();
    const base = new URL(baseUrl);
    $("a[href]").each((_, el) => {
      const href = $(el).attr("href");
      if (!href || href.startsWith("#") || href.startsWith("mailto:")) return;
      try {
        const abs = new URL(href, base).href;
        if (abs.startsWith(base.origin)) links.add(abs);
      } catch {}
    });

    for (const link of links) {
      await scrapeAndCrawl(link, depth + 1, maxDepth);
    }
  } catch (err) {
    console.log(chalk.red(`❌ Failed to scrape ${baseUrl}: ${err.message}`));
  }
}

// --- Chat Logic ---
async function answerQuestion(query) {
  const pages = await Page.find({ embedding: { $exists: true, $ne: [] } });
  if (!pages.length) return "No scraped data found.";

  const queryEmbedding = await getEmbedding(query);
  let best = { score: -1, page: null };

  for (const p of pages) {
    const score = cosineSimilarity(queryEmbedding, p.embedding);
    if (score > best.score) best = { score, page: p };
  }

  const context = best.page ? best.page.text.slice(0, 4000) : "";
  const prompt = `
  You are a smart assistant. Answer the question using only this content:
  ---
  ${context}
  ---
  Question: ${query}
  `;

  const completion = await client.chat.completions.create({
    model: "gpt-4o-mini",
    messages: [{ role: "user", content: prompt }],
  });

  return completion.choices[0].message.content.trim();
}

// --- Express API ---
const app = express();
app.use(express.json());

// Crawl endpoint
app.post("/crawl", async (req, res) => {
  const { url, depth = 2 } = req.body;
  if (!url) return res.status(400).json({ error: "Missing url" });
  await scrapeAndCrawl(url, 1, depth);
  res.json({ message: "Crawling completed" });
});

// Chat endpoint
app.post("/chat", async (req, res) => {
  const { query } = req.body;
  if (!query) return res.status(400).json({ error: "Missing query" });
  const answer = await answerQuestion(query);
  res.json({ answer });
});

// Start server
const PORT = 3000;
app.listen(PORT, () => console.log(chalk.magenta(`🚀 AI Crawler Agent running on port ${PORT}`)));