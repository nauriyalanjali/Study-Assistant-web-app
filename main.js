// StudyHub AI - Main JavaScript Utilities

function showToast(msg, duration = 3000) {
  const toast = document.getElementById('toast');
  if (!toast) return;
  toast.textContent = msg;
  toast.classList.add('show');
  setTimeout(() => toast.classList.remove('show'), duration);
}

// Close modal on outside click
document.addEventListener('click', (e) => {
  const modal = document.getElementById('timerModal');
  if (modal && e.target === modal) {
    modal.style.display = 'none';
  }
});

// Auto-hide sidebar on mobile when nav item clicked
document.querySelectorAll('.nav-item').forEach(item => {
  item.addEventListener('click', () => {
    const sidebar = document.getElementById('sidebar');
    if (sidebar && window.innerWidth < 900) {
      sidebar.classList.remove('open');
    }
  });
});

// Keyboard shortcut: Escape closes modals
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    const modal = document.getElementById('timerModal');
    if (modal) modal.style.display = 'none';
  }
});
