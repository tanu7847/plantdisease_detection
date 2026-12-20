import React, { useState } from "react";
import "./App.css";

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [leafImage, setLeafImage] = useState(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    setSelectedFile(file);
    if (file) {
      setLeafImage(URL.createObjectURL(file)); // ✅ Preview uploaded image
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!selectedFile) return alert("Please select an image!");

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch("https://plantdiseasedetection-production-8454199a.up.railway.app/predict", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();
      setPrediction({
        disease: data.disease,
        remedy: data.remedy,
        confidence: data.confidence,
      });
    } catch (error) {
      console.error("Error:", error);
    }
  };

  return (
    <div
      style={{
        textAlign: "center",
        marginTop: "0",
        minHeight: "100vh",
        backgroundImage: "url('/agro.png')", // ✅ background logo
        backgroundSize: "contain",
        backgroundPosition: "center top",
        backgroundRepeat: "no-repeat",
        display: "flex",
        justifyContent: "center",
        alignItems: "center",
      }}
    >
      {/* Card container */}
      <div
        style={{
          backgroundColor: "rgba(255, 255, 255, 0.9)", // ✅ white transparent
          padding: "20px",
          borderRadius: "12px",
          boxShadow: "0 4px 12px rgba(0,0,0,0.2)",
          maxWidth: "500px",
          width: "90%",
        }}
      >
        <h1>🌿 AgroAI - Plant Disease Detection 🌿</h1>

        <form onSubmit={handleSubmit}>
          <input type="file" onChange={handleFileChange} accept="image/*" />
          <br />
          <button type="submit">Predict</button>
        </form>

        {prediction && (
          <div>
            <h2>Prediction:</h2>
            <p><strong>Disease:</strong> {prediction.disease}</p>
            <p><strong>💊 Remedy:</strong> {prediction.remedy}</p>
            <p><strong>Confidence:</strong> {prediction.confidence}%</p>
          </div>
        )}

        {leafImage && (
          <div>
            <h2>Uploaded Leaf Image:</h2>
            <img src={leafImage} alt="Leaf" style={{ maxWidth: "100%" }} />
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
