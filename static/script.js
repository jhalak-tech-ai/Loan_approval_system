const form = document.getElementById("loanForm");
const resultDiv = document.getElementById("result");

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = form.querySelector(".btn");
  btn.disabled = true;
  btn.textContent = "Analyzing...";

  const formData = new FormData(form);
  const payload = {};
  formData.forEach((v, k) => { payload[k] = parseFloat(v); });

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (data.error) {
      resultDiv.className = "result rejected";
      resultDiv.innerHTML = `<h2>⚠️ Error</h2><p>${data.error}</p>`;
    } else {
      const approved = data.approved === 1;
      resultDiv.className = "result " + (approved ? "approved" : "rejected");
      resultDiv.innerHTML = `
        <h2>${data.message}</h2>
        <div class="stats">
          <div><strong>Confidence:</strong> ${data.confidence_percent}%</div>
          <div><strong>Risk Band:</strong> ${data.risk_band}</div>
        </div>
      `;
    }
  } catch (err) {
    resultDiv.className = "result rejected";
    resultDiv.innerHTML = `<h2>⚠️ Network Error</h2><p>${err.message}</p>`;
  } finally {
    resultDiv.classList.remove("hidden");
    btn.disabled = false;
    btn.textContent = "Check Eligibility";
  }
});