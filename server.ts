import express from "express";
import { createServer as createViteServer } from "vite";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json());

  // API routes
  app.get("/api/health", (req, res) => {
    res.json({ status: "ok", timestamp: new Date().toISOString() });
  });

  // Mock prediction endpoint for "API Integration" demonstration
  // In a real app, logic would be shared or the model loaded here.
  app.post("/api/predict", (req, res) => {
    const { sepalLength, sepalWidth, petalLength, petalWidth } = req.body;
    
    // Simple heuristic for simulation if model isn't here
    // In the frontend we'll use actual ML libraries.
    let species = "Iris-setosa";
    if (petalLength > 2.5) {
      species = petalLength > 4.8 ? "Iris-virginica" : "Iris-versicolor";
    }

    res.json({
      species,
      probabilities: {
        "Iris-setosa": species === "Iris-setosa" ? 0.98 : 0.01,
        "Iris-versicolor": species === "Iris-versicolor" ? 0.95 : 0.03,
        "Iris-virginica": species === "Iris-virginica" ? 0.97 : 0.02
      }
    });
  });

  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
