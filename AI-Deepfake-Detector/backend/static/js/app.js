// Navbar toggle for mobile
const menuToggle = document.querySelector(".menu-toggle");
const navbar = document.querySelector(".navbar");

if (menuToggle && navbar) {
  menuToggle.addEventListener("click", () => {
    navbar.classList.toggle("show");
  });
}



document.getElementById('uploadForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById('fileInput');
  const formData = new FormData();
  formData.append('file', fileInput.files[0]);

  const res = await fetch('http://127.0.0.1:8000/api/analyze/', {
    method: 'POST',
    body: formData
  });

  const data = await res.json();
  document.getElementById('result').innerText = `Result: ${data.result}`;
});
