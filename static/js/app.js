const ball = document.querySelector(".toggle-ball");
const items = document.querySelectorAll(
  ".container,.movie-list-title,.navbar-container,.sidebar,.left-menu-icon,.toggle"
);

ball.addEventListener("click", () => {
  items.forEach((item) => {
    item.classList.toggle("active");
  });
  ball.classList.toggle("active");
});

// HIDE NAVBAR ON SCROLL
let lastScrollTop = 0;
const navbar = document.querySelector('.navbar');

window.addEventListener('scroll', () => {
  let currentScroll = window.pageYOffset || document.documentElement.scrollTop;

  if (currentScroll > lastScrollTop) {
    // Scrolling down
    navbar.classList.add('hidden');
  } else {
    // Scrolling up
    navbar.classList.remove('hidden');
  }

  lastScrollTop = currentScroll <= 0 ? 0 : currentScroll;
});

// Convert genre text to bullet points
document.querySelectorAll(".movie-list-item-desc").forEach(desc => {
    // Get raw text and split by "|"
    const genres = desc.textContent.split("|").map(g => g.trim()).filter(Boolean);

    // Create a <ul> for the genres
    const ul = document.createElement("ul");
    ul.classList.add("movie-genres");

    genres.forEach(genre => {
        const li = document.createElement("li");
        li.textContent = genre;
        ul.appendChild(li);
    });

    // Clear original text and append the new bullet list
    desc.textContent = "";
    desc.appendChild(ul);
});
