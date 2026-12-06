import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.jsx';
import './styles.css';

// Connect the React application to the container in index.html.
createRoot(document.getElementById('root')).render(<App />);
